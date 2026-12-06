"""'Hang the headphones on the headphone stand, close the laptop, then place it into the vertical laptop stand.'

The steps the instruction names, done the way people do them (the official human demonstrations show the same plan):
  1. find the four named things in the head image (_see.identify_job: the three 'stands' are told apart by what is seen - the one under
     the laptop, a tall one, a low one);
  2. both arms at once:
       left:  the headphones first, as in the demonstrations: two displaced top looks at the stand (its top plate is the highest part
              there: height by parallax, centre and long axis from its outline); a top look at the headphones lying on the table (the
              outline is a U: two ear cups and the band); take one ear cup from above, a finger on each of its flat faces; lift; turn
              the headphones band-up and line the cups' axis up with the plate; slide them over the plate from the front, lower, let
              go, back out. (A two-finger hold is a hinge about the closing axis; the hold is put about where the weight is.)
              Then this hand steadies the laptop by its front edge for the lid.
       right: look at the laptop from its side (the profile: deck, hinge, open lid); push the lid shut round its hinge from behind;
              look at the vertical laptop stand from above.
     If the left hand cannot reach the headphones, the right hand first moves them (the same way up) to where it can.
  3. the laptop into the vertical stand (_laptop.py).
  4. both hands home.
Inputs: head + wrist RGB, joints, the instruction, the robot model and camera calibration, SAM 3 and a monocular depth model.
No mesh, asset, layout or task-configuration fact is used; sizes and poses all come from the images.
"""

from __future__ import annotations

import os

import numpy as np

from .. import calib, grasp as G, skills as S
from ..cameras import robot_mask
from ..ground import script
from ..hull import View
from ..motion import Grip, Hold, safe_joint_move
from . import _store_laptop_and_headphones_act as A
from . import _store_laptop_and_headphones_laptop as LPK
from . import _store_laptop_and_headphones_see as V
from . import _store_laptop_and_headphones_top as TP

TZ = calib.TABLE_Z
WR = calib.WRIST_NAMES
MOVE_V = 0.13
LAPTOP = bool(int(os.environ.get("RDSK_SLH_LAPTOP", "1")))
LID = bool(int(os.environ.get("RDSK_SLH_LID", "1")))  # development switch (component tests); always on in the frozen version
HP_LATE = 400  # no headphone pick starts after this step: the laptop's part takes ~250 of the 800
# The fingers drop in this far behind the open lid's back face before they come forward and push. An open lid leans back, so a
# vertical drop passes its top edge closer than it ends up: 2.8 cm leaves ~5 mm at the edge and the fingers often land on it; 5 cm
# does not (held-out: stopped on the way down 5 of 20 against about 3 of 4). The wider value is not the default yet: with the lid
# shut more often the laptop's hand-over is reached more often, and that part still has to be made safe first (see the task notes).
LID_OFF = float(os.environ.get("RDSK_SLH_LID_OFF", "0.028"))
UP_HOLD = float(os.environ.get("RDSK_SLH_UP", "0.02"))  # hold a cup this far from its centre towards the band (about where the weight is)


def _f(x, n=3):
    return [round(float(v), n) for v in np.ravel(x)]


# ---------------------------------------------------------------------------------------------------- looks


def grab(ctx, arm):
    """(cam, rgb, self mask) of an arm's wrist camera now."""
    return ctx.wrist_cam(arm), ctx.rgb(WR[arm]).copy(), S.wrist_self_mask(ctx, arm)


def go_look(ctx, arm, plan, what):
    yield from ctx.run({arm: safe_joint_move(ctx.arms, arm, ctx.q[arm], plan["q"], float(ctx.tg[arm]), via=ctx.shell.q_wide[arm], v=MOVE_V, tol=0.015,
                                             cap=50, what=what)}, what)
    yield from ctx.steps(2)
    return grab(ctx, arm)


def add_view(ctx, views, shot, prompts, region_pts, name, arm=None, union=False):
    cam, rgb, sm = shot
    v, info = None, {}
    for k in range(3):
        try:
            v, info = yield from ctx.call(V.wrist_view_job, cam, rgb, list(prompts), region_pts, sm, name, 0.6, ("object",), union)
            break
        except Exception as ex:  # busy GPU: try again
            ctx.note("view job failed", name, repr(ex)[:100])
            yield from ctx.steps(5)
    if v is not None:
        views.append(v)
    if ctx.shell.hook and not name.startswith("wide"):  # development records (eval_inproc --dump); the official route has no hook
        ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": v, "kind": name, "arm": arm})
    return info


def measure(ctx, W, role, arm=None, looks=(), zmax=0.25, res=0.003):
    """Hull of one of the named things: the head view, the wrist views from the observation pose and the given extra looks
    [(arm, plan)]. -> Estimate (or None)."""
    r = W["roles"][role]
    P = W["prompts"][role]
    co = V.coarse(ctx.head, r["mask"], None if role == "stand" else r.get("h_mono"), prior=zmax)
    views = [View(ctx.head, r["mask"], None, dilate=1, name="head")]
    infos = []
    union = role == "stand"
    for k, shot in enumerate(W["wide"]):
        info = yield from add_view(ctx, views, shot, P, co.points, f"wide{k}", k, union)
        infos.append(("wide", k, info.get("area"), info.get("sam")))
    region = co.points
    est = None
    if len(views) > 1:
        est = yield from ctx.call(A_hull, views, res, zmax, (r.get("h_mono") or 0.06) + 0.02)
        if est is not None and est.ok:
            region = est.points
    for k, (a, plan, what) in enumerate(looks):
        if plan is None:
            continue
        shot = yield from go_look(ctx, a, plan, what)
        info = yield from add_view(ctx, views, shot, P, region if not union else co.points, what, a, union)
        infos.append((what, a, info.get("area"), info.get("sam"), info.get("border")))
        est = yield from ctx.call(A_hull, views, res, zmax, (r.get("h_mono") or 0.06) + 0.02)
        if est is not None and est.ok:
            region = est.points
    if est is None:
        est = yield from ctx.call(A_hull, views, res, zmax, (r.get("h_mono") or 0.06) + 0.02)
    ctx.note("measure", role, {"views": infos, "n": len(est.points) if est is not None else 0,
                               "centre": None if est is None else _f(est.centre), "size": None if est is None else _f(est.size),
                               "h": None if est is None else round(est.height, 3)})
    if est is not None:
        est.views = list(views)
    return est


def A_hull(views, res, zmax, guess):
    return V.hull_job(views, res=res, zmax=zmax, guess_height=guess)


def see_all(ctx, phrases):
    """Observation pose: identify the four things, keep the head and wrist images."""
    rgb = ctx.rgb("cam_head").copy()
    rm = robot_mask(ctx.head, ctx.arms, ctx.q)
    ctx.mem["head_ref"] = rgb
    for k in range(4):  # a perception job can fail on a busy GPU (out of memory): wait a little, try again
        try:
            roles, depth, info = yield from ctx.call(V.identify_job, ctx.head, rgb, rm, phrases)
            break
        except Exception as ex:
            ctx.note("identify failed", repr(ex)[:120])
            if k == 3:
                raise
            yield from ctx.steps(8)
    ctx.mem["depth_head"] = depth
    W = {"roles": roles, "prompts": V.role_prompts(phrases), "wide": [grab(ctx, 0), grab(ctx, 1)], "head_rgb": rgb, "excl": rm}
    for k in ("hp", "lap", "support", "stand", "rack"):
        r = roles.get(k)
        if r is not None:
            # where it stands: the centre of its monocular-depth shape (projecting a tall thing's whole mask onto the table puts it
            # 15-20 cm too far back); without depth, the mask's lowest part on the table
            r["xy"] = None
            if depth is not None:
                e = V.O.from_depth(ctx.head, r["mask"], depth)
                if e.ok:
                    r["xy"] = np.asarray(e.centre, np.float64)
            if r["xy"] is None:
                vs, us = np.nonzero(r["mask"])
                low = vs >= np.percentile(vs, 70)
                m2 = np.zeros_like(r["mask"])
                m2[vs[low], us[low]] = True
                r["xy"] = np.nanmedian(ctx.head.mask_points_on_plane(m2, TZ + 0.01), 0)[:2]
    ctx.note("identify", info, {k: (None if roles.get(k) is None else _f(roles[k]["xy"])) for k in ("hp", "lap", "support", "stand", "rack")})
    return W


def obstacles_of(W, skip=(), step=3):
    """Coarse points of the named things (arm clearance)."""
    out = []
    for k in ("hp", "lap", "support", "stand", "rack"):
        if k in skip:
            continue
        e = W.get("est", {}).get(k)
        if e is not None and e.ok:
            out.append(e.points[::step])
    return np.concatenate(out) if out else None


# ---------------------------------------------------------------------------------------------------- headphone stand


def measure_stand(ctx, arm, W):
    r = W["roles"]["stand"]
    if r is None:
        return None
    # where it stands, from the head view and the observation-pose wrist views (the monocular centre of a tall thin thing is cm off)
    e0 = yield from measure(ctx, W, "stand", arm, looks=[], zmax=0.34, res=0.004)
    xy = np.asarray(e0.centre, np.float64) if (e0 is not None and e0.ok) else r["xy"]
    h = r.get("h_mono") or 0.2
    # the top bar: a low look from the front at its height (the monocular height runs low on it: aim a little higher), then the hull
    target = np.array([xy[0], xy[1], TZ + max(0.16, min(0.26, h + 0.04))])
    plan = ctx.rig.plan_look(arm, target, ctx.q[arm], dists=(0.36, 0.32, 0.42), elevs_deg=(8.0, 15.0, 22.0, 30.0), azims_deg=(0.0, -20.0, 20.0, 40.0),
                             min_z=TZ + 0.12)
    est = yield from measure(ctx, W, "stand", arm, looks=[(arm, plan, "stand_low")], zmax=0.34, res=0.003)
    if est is None or not est.ok:
        return None
    cr = V.cradle_shape(est)
    if cr is None:
        return None
    # a top look over the bar: its outline (centre, long axis) from above
    tp = ctx.rig.plan_top_look(arm, cr["top"], ctx.q[arm], heights=(0.2, 0.24, 0.17, 0.28))
    if tp is not None:
        shot = yield from go_look(ctx, arm, tp, "stand_top")
        views = list(est.views)
        info = yield from add_view(ctx, views, shot, W["prompts"]["stand"], est.points, "stand_top", arm, True)
        if len(views) > len(est.views):
            e2 = yield from ctx.call(A_hull, views, 0.003, 0.34, 0.25)
            if e2 is not None and e2.ok:
                c2 = V.cradle_shape(e2)
                if c2 is not None and abs(c2["top"][2] - cr["top"][2]) < 0.04:
                    est, cr = e2, c2
                    est.views = views
        ctx.note("stand top look", info.get("area"), info.get("sam"))
    W.setdefault("est", {})["stand"] = est
    ctx.note("cradle", cr["info"])
    return cr


# ---------------------------------------------------------------------------------------------------- headphones


def front_of(cr):
    """Unit (2,) from the stand towards where the headphones are slid on from: the bar's side facing the robot (a stand is used from
    the side its user stands at; where the thin pole is relative to the bar is not seen reliably enough in the hull to decide it)."""
    ax = cr["axis"]
    n = np.array([-ax[1], ax[0]])
    return n if n[1] < 0 else -n


# ---------------------------------------------------------------------------------------------------- top looks (stand plate, headphones)


def top_shot(ctx, arm, pts, heights, what):
    """Go to a top look that frames pts clear of the border and of the hand's own fingers. -> (cam, rgb, self mask) or None."""
    sm = S.wrist_self_mask(ctx, arm)
    plan = yield from ctx.call(TP.frame_look, ctx.rig, arm, ctx.q[arm].clone(), pts, heights, sm, pool="cpu")
    if plan is None:
        ctx.note("top look: no viewpoint", what)
        return None
    shot = yield from go_look(ctx, arm, plan, what)
    if ctx.shell.hook:  # development records (eval_inproc --dump)
        ctx.shell.hook("look", ctx, {"rgb": shot[1], "cam": shot[0], "view": None, "kind": what, "arm": arm})
    return shot


def top_cands(ctx, shot, prompts, generic=("object",)):
    for k in range(3):  # a busy GPU: try again
        try:
            c = yield from ctx.call(TP.cands_job, shot[0], shot[1], list(prompts), shot[2], tuple(generic))
            return c
        except Exception as ex:
            ctx.note("cands job failed", repr(ex)[:100])
            yield from ctx.steps(5)
    return []


def measure_plate(ctx, arm, W):
    """The stand's top plate from a top look and the stand's parts in the head view (TP.plate_from); a second look, aimed at it, when
    the first cuts it. -> cradle dict or None."""
    r = W["roles"]["stand"]
    if r is None:
        return None
    aim = TP.plate_guess(ctx.head, r["mask"])
    if not np.isfinite(aim).all():
        return None
    parts = []
    for k in range(3):  # a busy GPU: try again
        try:
            parts = yield from ctx.call(TP.head_parts_job, ctx.head, W["head_rgb"], list(W["prompts"]["stand"]), W["excl"], r["mask"])
            break
        except Exception as ex:
            ctx.note("head parts job failed", repr(ex)[:100])
            yield from ctx.steps(5)
    if ctx.shell.hook:  # development record: the head image this is read against
        ctx.shell.hook("look", ctx, {"rgb": W["head_rgb"], "cam": ctx.head, "view": None, "kind": "head", "arm": None, "extra": {"stand": r["mask"]}})
    cr, infos = None, []
    for n in range(2):
        shot = yield from top_shot(ctx, arm, TP.ring(aim, 0.06, aim[2]), (0.24, 0.2), f"plate{n}")
        if shot is None:
            break
        c = yield from top_cands(ctx, shot, W["prompts"]["stand"])
        cr, info = TP.plate_from(ctx.head, r["mask"], parts, shot, c)
        infos.append({k_: v_ for k_, v_ in info.items() if k_ != "aim"})
        if cr is not None or info.get("aim") is None or not info.get("cut"):
            break
        aim = np.asarray(info["aim"], np.float64)
    ctx.note("plate", None if cr is None else cr["info"], {"looks": infos})
    return cr


def measure_hp_top(ctx, arm, W, xy=None):
    """The headphones from a top look (TP.hp_top_shape); looked at again, framed on their outline, when the first view cuts them.
    -> shape dict or None."""
    r = W["roles"]["hp"]
    if r is None and xy is None:
        return None
    xy = np.asarray(r["xy"] if xy is None else xy, np.float64)[:2]
    P = W["prompts"]["hp"]
    pts, heights = TP.ring(xy, 0.11, TZ + 0.03), (0.33, 0.29)
    sh, got = None, None
    for n in range(3):
        shot = yield from top_shot(ctx, arm, pts, heights, f"hp_top{n}")
        if shot is None:
            return None
        c = yield from top_cands(ctx, shot, P, ())
        got = TP.pick_hp_mask(shot[0], c, P, xy, shot[2], max_off=0.25)
        if got is None:
            ctx.note("hp top look: not found", n, len(c))
            if n >= 1:
                break
            heights = (0.4,)  # from higher: a wider view
            continue
        m, sc, is_cut, c_xy = got
        if is_cut and n < 2:  # frame the outline itself and look again
            F = shot[0].mask_points_on_plane(m, TZ + 0.03)
            F = F[np.isfinite(F).all(1)]
            pts = F[:: max(1, len(F) // 60)]
            xy = c_xy
            sh = TP.hp_top_shape(shot[0], m) or sh
            continue
        sh = TP.hp_top_shape(shot[0], m) or sh
        break
    ctx.note("hp shape", None if sh is None else sh["info"])
    if sh is not None:
        sh["by"] = arm
        W["hp_by"] = arm
        if ctx.shell.hook:
            ctx.shell.hook("pose", ctx, {"c": np.r_[sh["mid"], TZ]})
    return sh


def cup_pick(ctx, arm, plan, what="hp"):
    """Run a TP cup grasp: to the pre-grasp, straight in, close, squeeze, lift. -> gripper reading after the lift (0 = nothing)."""
    oc = G.open_cmd(plan["half"])
    yield from ctx.run({arm: safe_joint_move(ctx.arms, arm, ctx.q[arm], plan["q_pre"], oc, via=ctx.shell.q_wide[arm], v=MOVE_V, tol=0.02, cap=70,
                                             what="to_pre")}, "to_pre")
    yield from ctx.run({arm: A.path_motion(plan["down"], oc, "down")}, "down", until=A.lag_guard(ctx, arm, 0.012))
    yield from ctx.run({arm: Grip(None, 0.0, min_t=3, cap=14, ramp=0.2, what="close")}, "close")
    yield from ctx.run({arm: Hold(None, 0.0, n=3, what="squeeze")}, "squeeze")
    r0 = float(ctx.grip[arm])
    if r0 < 0.006:
        return 0.0
    yield from ctx.run({arm: A.path_motion(plan["lift"], 0.0, "lift")}, "lift")
    return float(ctx.grip[arm])


def let_go_up(ctx, arm, up=0.07):
    yield from ctx.run({arm: Grip(None, 1.0, min_t=2, cap=8, ramp=0.3, what="open")}, "open")
    p, R = A.fk(ctx.arms, arm, ctx.q[arm])
    traj, ok, _ = A.cart_traj(ctx.arms, arm, ctx.q[arm], [(p, R), (p + np.array([0.0, 0.0, up]), R)], ds=0.012)
    yield from ctx.run({arm: A.path_motion(traj, 1.0, "up")}, "up")


def hang_cup(ctx, arm, W, cr, sh, on_plan=None):
    """Take the headphones by an ear cup and hang them on the cradle. -> True, False, or 'noplan' (this arm cannot do it from here)."""
    if ctx.t > HP_LATE:  # what is left of the episode goes to the laptop
        ctx.note("hp: too late to start")
        return False
    front = front_of(cr)
    plan = None
    for attempt in range(2):
        Rd = A.hang_rotation(sh, cr["axis"])
        plan = yield from ctx.call(TP.plan_cup_hang, ctx.arms, arm, ctx.q[arm].clone(), sh, cr, front, Rd, 0.12, UP_HOLD, pool="cpu")
        ctx.note("hp grasps", {"front": _f(front, 2), "Rd_up": _f(Rd[:, 2], 2), "plan": plan is not None, "try": attempt})
        if plan is None:
            return "noplan" if attempt == 0 else False
        if on_plan is not None:
            on_plan()
        ctx.note("hp pick plan", {"k": plan["k"], "lean": round(plan["lean"], 2), "pos": _f(plan["pos"]), "half": round(plan["half"], 3)})
        r = yield from cup_pick(ctx, arm, plan)
        ctx.note("hp picked", round(r, 3))
        if r >= 0.006:
            break
        yield from let_go_up(ctx, arm)
        ctx.note("hp: not picked")
        if attempt == 1 or ctx.t > HP_LATE:
            return False
        sh2 = yield from measure_hp_top(ctx, arm, W, xy=sh["mid"])  # they may have been pushed: look again
        if sh2 is None:
            return False
        sh = sh2
        W["hp_shape"] = sh
    hang = plan["hang"]
    ctx.note("hp hang", {"start": _f(hang["s_p"]), "rest": _f(hang["r_p"])})
    yield from ctx.run({arm: A.path_motion(hang["turn"], 0.0, "hp_turn")}, "hp_turn")
    if ctx.shell.hook:  # development record only
        ctx.shell.hook("all", ctx, {"tag": "after_turn"})
        ctx.shell.hook("pose", ctx, {"c": hang["s_p"]})
    why = yield from ctx.run({arm: A.path_motion(hang["slide"], 0.0, "hp_slide")}, "hp_slide", until=A.lag_guard(ctx, arm, 0.03))
    if not why:
        why = yield from ctx.run({arm: A.path_motion(hang["lower"], 0.0, "hp_lower")}, "hp_lower", until=A.lag_guard(ctx, arm, 0.008))
    if why:
        ctx.note("hp: blocked on the way", why)
    if ctx.shell.hook:
        ctx.shell.hook("all", ctx, {"tag": "before_release"})
    yield from ctx.run({arm: Grip(None, 1.0, min_t=4, cap=12, ramp=0.15, what="hp_open")}, "hp_open")
    yield from ctx.steps(3)
    if hang["back"] is not None:
        yield from ctx.run({arm: A.path_motion(hang["back"], 1.0, "hp_back")}, "hp_back")
    if ctx.shell.hook:  # development record only
        ctx.shell.hook("all", ctx, {"tag": "after_hang"})
    return True


def relay_cup(ctx, arm, W):
    """The other hand moves the headphones, the same way up, sideways to where the hanging hand can work. -> whether it did."""
    sh = yield from measure_hp_top(ctx, arm, W)
    if sh is None:
        return False
    plan = yield from ctx.call(TP.plan_cup_move, ctx.arms, arm, ctx.q[arm].clone(), sh, (-0.12, -0.08, -0.16, -0.04), pool="cpu")
    if plan is None:
        ctx.note("relay: no plan")
        return False
    ctx.note("relay", {"dx": round(plan["dx"], 3), "k": plan["k"]})
    r = yield from cup_pick(ctx, arm, plan)
    ctx.note("relay picked", round(r, 3))
    if r < 0.006:
        yield from let_go_up(ctx, arm)
        return False
    yield from ctx.run({arm: A.path_motion(plan["carry"], 0.0, "relay_carry")}, "relay_carry")
    yield from let_go_up(ctx, arm, 0.08)
    W["hp_xy_new"] = np.asarray(sh["mid"], np.float64) + np.array([plan["dx"], 0.0])
    return True


def left_job(ctx, W):
    """The headphones first (the demonstrations start with them), then this hand steadies the laptop for the lid."""
    arm = 0
    ok = False
    cr = yield from measure_plate(ctx, arm, W)
    if cr is None:  # the hull route (side look + top look)
        cr = yield from measure_stand(ctx, arm, W)
        if cr is not None and not (0.16 < cr["top"][2] - TZ < 0.40 and 0.04 < cr["length"] < 0.22):
            ctx.note("cradle: not a stand's top", cr["info"])
            cr = None
    if cr is None:
        ctx.note("stand not measured")
        ctx.result["hp"] = "no stand"
        W["relay"] = "no"
    elif W["roles"]["hp"] is None:
        W["relay"] = "no"
    else:
        W["cradle"] = cr

        def planned():
            W.setdefault("relay", "no")

        res = "noplan"
        sh = yield from measure_hp_top(ctx, arm, W)
        if sh is not None:
            W["hp_shape"] = sh
            res = yield from hang_cup(ctx, arm, W, cr, sh, planned)
        if res == "noplan" and W.get("relay") is None:
            ctx.note("hp: out of this hand's reach, asking the other hand to move it")
            W["relay"] = "ask"
            yield from S.retreat(ctx, arm)
            yield from S.wait_until(ctx, lambda: W.get("relay") in ("done", "failed"), max_steps=450)
            res = False
            if W.get("relay") == "done":
                sh = yield from measure_hp_top(ctx, arm, W, xy=W.get("hp_xy_new"))
                if sh is not None:
                    W["hp_shape"] = sh
                    res = yield from hang_cup(ctx, arm, W, cr, sh)
        W.setdefault("relay", "no")
        ok = res is True
        ctx.result["hp"] = ok
    W["hp_done"] = True
    if LID and W["roles"]["lap"] is not None:
        # hold the laptop by its front edge while the other hand pushes its lid shut (pushed alone, the light laptop slides and tips
        # on its stand before the lid turns on its hinge)
        yield from S.wait_until(ctx, lambda: "lid" in W, max_steps=200)
        if W.get("lid") is not None:
            W["anchored"] = yield from LPK.anchor(ctx, arm, W["lid"], lambda: W.get("lid_done") is not None,
                                                  on_hold=lambda: W.__setitem__("anchor_ready", True))
        W["anchored"] = W.get("anchored", False)
    yield from S.retreat(ctx, arm)
    return ok


# ---------------------------------------------------------------------------------------------------- laptop lid


def measure_lid(ctx, arm, W):
    r = W["roles"]["lap"]
    xy = r["xy"]
    obst = obstacles_of(W, skip=("lap", "support"))
    # the laptop seen from its right side, low: the profile (deck, hinge, lid)
    tgt = np.array([xy[0], xy[1] - 0.04, TZ + 0.12])
    side = ctx.rig.plan_look(arm, tgt, ctx.q[arm], dists=(0.34, 0.3, 0.4), elevs_deg=(10.0, 16.0, 22.0), azims_deg=(90.0, 75.0, 105.0, 60.0), min_z=TZ + 0.1,
                             obstacles=obst)
    est = yield from measure(ctx, W, "lap", arm, looks=[(arm, side, "lap_side")], zmax=0.25, res=0.003)
    if est is None or not est.ok:
        return None
    W.setdefault("est", {})["lap"] = est
    lid = V.lid_shape(est)
    ctx.note("lid", None if lid is None else lid["info"], dict(V.LAST))
    return lid


def close_lid(ctx, arm, lid):
    plan = yield from ctx.call(A.plan_lid_side, ctx.arms, arm, ctx.q.clone()[arm], lid, LID_OFF, pool="cpu")
    if plan is None:
        ctx.note("lid: no plan")
        return False
    ctx.note("lid plan", {"tilt": plan["tilt"], "rho": round(plan["rho"], 3), "phi": plan["flip"], "h_in": plan.get("h_in")})
    g = 0.0
    obst = obstacles_of(ctx.mem["W"])
    yield from ctx.run({arm: safe_joint_move(ctx.arms, arm, ctx.q[arm], plan["q_above"], g, via=ctx.shell.q_wide[arm], v=MOVE_V, tol=0.015, cap=60,
                                             what="lid_above", obstacles=obst, obstacle_margin=0.01)}, "lid_above")
    why = yield from ctx.run({arm: A.path_motion(plan["down"], g, "lid_down")}, "lid_down", until=A.lag_guard(ctx, arm, 0.01))
    if not why:
        why = yield from ctx.run({arm: A.path_motion(plan["sweep"], g, "lid_sweep")}, "lid_sweep", until=A.lag_guard(ctx, arm, 0.015))
    if why:
        ctx.note("lid: blocked", why)
    yield from ctx.steps(3)
    p, R = A.fk(ctx.arms, arm, ctx.q[arm])
    up = p + np.array([0.0, 0.0, 0.10])
    traj, ok, _ = A.cart_traj(ctx.arms, arm, ctx.q[arm], [(p, R), (up, R)], ds=0.012)
    yield from ctx.run({arm: A.path_motion(traj, g, "lid_up")}, "lid_up")
    return True


def laptop_top_look(ctx, arm, W, lid):
    """After the lid: a top look at the laptop - is the screen still standing up, and where the shut laptop lies (front edge, axes).
    -> dict (or None)."""
    c = 0.5 * (np.asarray(lid["front"]) + np.asarray(lid["hinge"][:2]))
    plan = ctx.rig.plan_top_look(arm, np.r_[c, lid["deck_z"]], ctx.q[arm], heights=(0.30, 0.34, 0.26, 0.38))
    if plan is None:
        return None
    cam, rgb, sm = yield from go_look(ctx, arm, plan, "lap_top")
    got = yield from ctx.call(LPK.closed_from_top, cam, rgb, sm, W["prompts"]["lap"], lid)
    if ctx.shell.hook:
        ctx.shell.hook("look", ctx, {"rgb": rgb, "cam": cam, "view": None, "kind": "lap_top", "arm": arm})
    ctx.note("laptop top look", None if got is None else got.get("info"))
    return got


def measure_rack(ctx, arm, W):
    r = W["roles"]["rack"]
    if r is None:
        return None
    xy = r["xy"]
    obst = obstacles_of(W, skip=("rack",))
    tgt = np.array([xy[0], xy[1], TZ + 0.025])
    top = ctx.rig.plan_top_look(arm, tgt, ctx.q[arm], heights=(0.22, 0.26, 0.19, 0.3), obstacles=obst)
    low = ctx.rig.plan_look(arm, tgt, ctx.q[arm], dists=(0.28, 0.24, 0.32), elevs_deg=(18.0, 25.0, 32.0), azims_deg=(0.0, 30.0, -30.0), obstacles=obst)
    est = yield from measure(ctx, W, "rack", arm, looks=[(arm, top, "rack_top"), (arm, low, "rack_low")], zmax=0.15, res=0.0025)
    if est is None or not est.ok:
        return None
    W.setdefault("est", {})["rack"] = est
    rk = V.rack_shape(est)
    ctx.note("rack", None if rk is None else rk["info"])
    return rk


def right_job(ctx, W):
    arm = 1
    ok = False
    lid = None
    if W["roles"]["lap"] is not None and LID:
        lid = yield from measure_lid(ctx, arm, W)
    W["lid"] = lid
    # the headphones come first: move them over if the other hand asks
    yield from S.wait_until(ctx, lambda: W.get("relay") is not None, max_steps=450)
    if W.get("relay") == "ask":
        moved = False
        if ctx.t < HP_LATE:
            moved = yield from relay_cup(ctx, arm, W)
        yield from S.retreat(ctx, arm)
        W["relay"] = "done" if moved else "failed"
    if lid is not None:
        yield from S.wait_until(ctx, lambda: "anchored" in W or W.get("anchor_ready"), max_steps=500)
        ok = yield from close_lid(ctx, arm, lid)
        W["lid_done"] = ok
        if ok:
            got = yield from laptop_top_look(ctx, arm, W, lid)
            W["closed"] = got
            if got is not None and got.get("open"):
                ctx.note("lid still open after the push")
                ok = False
    ctx.result["lid"] = bool(ok)
    W.setdefault("lid_done", False)
    if ok and LAPTOP:  # the vertical stand now (the laptop needs it)
        W["rack_shape"] = yield from measure_rack(ctx, arm, W)
    yield from S.retreat(ctx, arm)
    return ok


# ---------------------------------------------------------------------------------------------------- script


@script(r"hang the (?P<hp>[a-z ]+?) on the (?P<stand>[a-z ]+?), close the (?P<lap>[a-z ]+?),? then place it (?:into|in|onto|on) the (?P<rack>[a-z ]+?)\.?\s*$")
def store_laptop_and_headphones(ctx, hp, stand, lap, rack):
    phrases = {"hp": hp, "stand": stand, "lap": lap, "rack": rack}
    yield from S.observe_pose(ctx)
    W = yield from see_all(ctx, phrases)
    ctx.mem["W"] = W
    yield from ctx.parallel(left_job(ctx, W), right_job(ctx, W))
    if LAPTOP:
        yield from LPK.laptop_to_rack(ctx, W)
    yield from S.go_home(ctx)
    yield from S.hold(ctx)
