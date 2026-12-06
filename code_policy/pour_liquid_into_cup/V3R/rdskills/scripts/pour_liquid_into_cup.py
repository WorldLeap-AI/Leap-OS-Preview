"""'Pour the <liquid> from the <bottle> into the <cup>.' (pour_liquid_into_cup, standard and random: one script, one code path).

The manner of the official human demonstrations: the hand on the bottle's side takes the bottle from the side with its fingers level,
lifts it, carries it upright to beside the cup and rolls about its own pointing direction, so the bottle tips sideways over the cup's
mouth; it waits there for the liquid to run out, rolls back upright and stands the bottle back where it was.

Everything comes from the cameras and the robot model: the bottle (axis, height, width where it is held) and the cup (mouth centre,
radius, rim height) are visual hulls from the head image plus a low and a top wrist look; the cup's mouth is the round part of its
outline seen from above. Category priors only (a filled bottle is held about a third of the way up; liquid leaves a bottle past about
110 deg). The pouring motion is rdskills.pouring's plan (carry, tip, wait, roll back).

The end (skills.work_until_done): the script's own check compares the cup's opening in the head image with the first look at the
scene, taken before anything was poured (liquid in the cup changes what the opening shows). If the cup holds liquid, both hands go
home and the script keeps looking from there; if nothing has been poured yet, or the opening looks as it did before, it pours (again):
it looks, measures, takes the bottle, pours and stands the bottle back.
"""

import cv2
import numpy as np

from .. import calib, pouring as PR, skills as S
from ..cameras import robot_mask
from ..ground import phrase_prompts, script
from . import _pour_liquid_into_cup_geom as PG
from . import _pour_liquid_into_cup_pour as PP

TZ = calib.TABLE_Z
BOTTLE_LOOKS = ("low", "top")
PRE_D = 0.08  # the pre-grasp this far back along the approach (further back leaves fewer reachable headings near the robot)
PATTERN = r"^pour the (?P<stuff>[\w\- ]+?) from the (?P<src>[\w\- ]+?) into the (?P<dst>[\w\- ]+?)\.?$"
# the check: the cup's opening in the head image now against the first look (both hands at the observation pose then)
OPEN_SHARE = 0.7  # [src:hand-set] the inner part of the measured mouth circle (radius share) that is compared: the rim and its edge are left out
OPEN_GRID = 0.002  # [src:hand-set] spacing (m) of the points laid over the opening and projected into the head image
OPEN_MIN_PX = 20  # [src:hand-set] fewer head pixels than this over the opening (out of view, behind an arm): no verdict from this image
# [src:hand-set] a pixel of the opening counts as changed past this CIELAB distance (OpenCV 8-bit units) from the first look; on head
#   frames of held-out V1R episodes (seeds 100, 103, 104) an untouched opening differed by a median 3-6 units, liquid in it by 16-70
PIX_DE = 12.0
# [src:hand-set] the cup holds liquid when at least this share of the opening's pixels changed (same frames: <= 0.02 before any pour,
#   0.6-0.98 with liquid in the cup)
FILLED = 0.3
SETTLE = 2  # [src:hand-set] control steps before the head image is read for the check (a fresh frame after the hands moved)
# [src:hand-set] the source's looks are planned for a thing this tall when the monocular depth gives no height (planned for the
#   default 6 cm, the low look stood so close that a bottle's top was out of its picture and the hull was cut at the guess)
SRC_PLAN_H = 0.24
APPROACH_MARGIN = 0.012  # [src:hand-set] clearance (m) of the arm's body model from the measured bottle and cup on the way to the pre-grasp
CUP_PAD = 0.006  # [src:hand-set] padding (m) on the cup's measured mouth radius for that check (a handle sticks out of the round mouth)


def _pick_source(founds):
    """The bottle to pour from: the best-scored one the arms can reach (things out of reach cannot be poured from)."""
    ok = [f for f in founds if PG.reachable_xy(f.xy)]
    return (ok or founds)[0] if founds else None


def _pick_target(founds, src):
    """The cup: the best-scored one that is not the bottle itself."""
    for f in founds:
        if (f.mask & src.mask).sum() < 0.3 * f.mask.sum() and np.hypot(f.xy[0] - src.xy[0], f.xy[1] - src.xy[1]) > 0.05 and PG.reachable_xy(f.xy):
            return f
    return None


def _dev(ctx, what, xy):
    """Development record (the in-process tools print the true pose beside it; nothing here reads it back)."""
    if ctx.shell.hook is not None:
        ctx.shell.hook("pose", ctx, {"c": np.asarray(xy, dtype=np.float64)[:2], "what": what})


def _opening_points(c, r, z):
    """Points (N, 3) over the inner part of the cup's opening at the rim's height: seen from the head camera, the pixels they fall on
    show the inside of the cup (or what is in it)."""
    h = OPEN_SHARE * r
    g = np.arange(-h, h + 1e-9, OPEN_GRID)
    X, Y = np.meshgrid(g, g)
    keep = X ** 2 + Y ** 2 <= h * h
    return np.stack([c[0] + X[keep], c[1] + Y[keep], np.full(int(keep.sum()), z)], 1)


def opening_change(cam, ref, now, rm, pts):
    """Share of the opening's head pixels whose colour changed since the reference image (both from the same fixed head camera),
    leaving out the robot's own arms now (rm). -> (share or None when too few pixels are in view, number of pixels compared)."""
    u, v, d = cam.project(pts)
    ui, vi = np.floor(u).astype(int), np.floor(v).astype(int)
    ok = (d > 0.05) & (ui >= 0) & (ui < cam.W) & (vi >= 0) & (vi < cam.H)
    pix = np.unique(np.stack([vi[ok], ui[ok]], 1), axis=0) if ok.any() else np.zeros((0, 2), int)
    if len(pix):
        pix = pix[~rm[pix[:, 0], pix[:, 1]]]
    if len(pix) < OPEN_MIN_PX:
        return None, int(len(pix))
    la = cv2.cvtColor(np.ascontiguousarray(ref), cv2.COLOR_RGB2LAB).astype(np.float32)[pix[:, 0], pix[:, 1]]
    lb = cv2.cvtColor(np.ascontiguousarray(now), cv2.COLOR_RGB2LAB).astype(np.float32)[pix[:, 0], pix[:, 1]]
    return float((np.linalg.norm(la - lb, axis=1) > PIX_DE).mean()), int(len(pix))


def attempt(ctx, st, p_src, p_dst):
    """One go at the task from what the cameras show now: look, measure the bottle and the cup, take the bottle, pour, stand it back.
    -> False when there is nothing to do it with (no bottle or cup found or measured, no grasp to try), else True."""
    yield from S.observe_pose(ctx)
    if not st["pours"]:  # the scene before anything was poured, both hands out of the head camera's way: the check's reference
        st["ref"] = ctx.rgb("cam_head").copy()
    f_src = yield from S.see(ctx, p_src, threshold=0.2)
    f_dst = yield from S.see(ctx, p_dst, threshold=0.2)
    yield from S.scene(ctx)
    src_f = _pick_source(f_src or [])
    dst_f = _pick_target(f_dst or [], src_f) if src_f is not None else None
    if src_f is None or dst_f is None:
        ctx.result["fail"] = "source or target not found"
        return False
    a_src = 1 if src_f.xy[0] > 0 else 0
    a_dst = 1 - a_src
    # both looks at once (one arm each) when the two are far enough apart for the arms not to meet; otherwise one after the other
    if abs(src_f.xy[0] - dst_f.xy[0]) > 0.16:
        e_src, e_dst = yield from ctx.parallel(S.inspect(ctx, src_f, p_src, looks=BOTTLE_LOOKS, arm=a_src, only_arm=True, plan_h=SRC_PLAN_H,
                                                         guess_height=SRC_PLAN_H, drop_bad_top=True),
                                               S.inspect(ctx, dst_f, p_dst, looks=("low", "top"), arm=a_dst, only_arm=True))
    else:
        e_src = yield from S.inspect(ctx, src_f, p_src, looks=BOTTLE_LOOKS, arm=a_src, plan_h=SRC_PLAN_H, guess_height=SRC_PLAN_H, drop_bad_top=True)
        e_dst = yield from S.inspect(ctx, dst_f, p_dst, looks=("low", "top"), arm=a_dst)
    if e_src is None or not e_src.ok or e_dst is None or not e_dst.ok:
        ctx.result["fail"] = "no estimate"
        return False
    m = PG.mouth_of(e_dst)
    if m is None:
        ctx.result["fail"] = "no mouth"
        return False
    mouth_c, mouth_r, minfo = m
    rim = np.array([mouth_c[0], mouth_c[1], TZ + e_dst.height])
    st["mouth"] = (np.asarray(mouth_c[:2], dtype=np.float64), float(mouth_r), float(rim[2]))
    b_c, b_r, binfo = yield from ctx.call(PG.bottle_body, e_src, pool="cpu")
    mouth_src = np.array([b_c[0], b_c[1], TZ + e_src.height])
    ctx.result["mouth"] = [round(float(v), 4) for v in rim] + [round(mouth_r, 4)]
    ctx.result["bottle"] = [round(float(b_c[0]), 4), round(float(b_c[1]), 4), round(float(b_r), 4), round(float(e_src.height), 4)]
    ctx.note("pour targets", {"source_h": round(e_src.height, 3), "body": ctx.result["bottle"], "body_info": binfo, "rim": np.round(rim, 4).tolist(),
                              "rim_r": round(mouth_r, 4), "mouth": minfo})
    _dev(ctx, "bottle", b_c)
    _dev(ctx, "cup", mouth_c)
    cands = PG.side_grasps_at(e_src, b_c, b_r)
    if not cands:
        ctx.result["fail"] = "source too wide for a side grasp"
        return False
    cands = PG.order_side_grasps(cands, PG.pour_heading(b_c, mouth_c))
    _, other = S.obstacles_except(ctx, src_f.mask)
    clutter, _ = S.obstacles_except(ctx, src_f.mask | dst_f.mask)  # the other things on the table: the arm and the pour keep clear of them
    # the bottle itself is an obstacle on the way to the pre-grasp (the hand comes from its top look, right above a 20 cm bottle)
    body = PG.cylinder_points(b_c, b_r + 0.004, e_src.height)
    # on the way to the pre-grasp the whole arm stays clear of the bottle and the cup as measured (both upright round bodies)
    cup_body = PG.cylinder_points(np.asarray(mouth_c[:2], dtype=np.float64), float(mouth_r) + CUP_PAD, e_dst.height)
    clear = {"obstacles": np.concatenate([body, cup_body], 0), "top": TZ + e_src.height, "margin": APPROACH_MARGIN, "alts": 3,
             "soft": clutter, "soft_margin": 0.0}
    # the hand that looked at the cup goes home first (out of the way of the bottle on its way to the cup) while the other one grasps
    held, _ = yield from ctx.parallel(S.pick(ctx, e_src, arm=a_src, cands=cands, lift=0.03, retries=1, other_mask=other, obstacles=body, pre_d=PRE_D, only_arm=True,
                                             approach_clear=clear),
                                      S.go_home(ctx, arms=(a_dst,)))
    if held is None:
        ctx.result["fail"] = "source not grasped"
        return True
    ctx.result["arm"] = held.arm
    t0 = ctx.t
    pl = yield from PP.pour(ctx, held, rim, float(mouth_r), mouth_src, clutter=clutter)
    if pl is not None:
        st["pours"] += 1
    ctx.result["poured"] = st["pours"]
    ctx.result["pour_steps"] = ctx.t - t0
    yield from PR.put_back(ctx, held)
    yield from S.retreat(ctx, held.arm)  # out of the head camera's view of the cup; the reset comes after the check
    return True


@script(PATTERN)
def pour_liquid(ctx, stuff, src, dst):
    p_src, p_dst = phrase_prompts(src), phrase_prompts(dst)
    st = ctx.mem.setdefault("pour_liquid", {"pours": 0, "ref": None, "mouth": None})

    def check(c):
        """Done when a pour has happened and the cup's opening shows liquid: its head pixels differ from the first look."""
        if not st["pours"] or st["ref"] is None or st["mouth"] is None:
            return False, "nothing poured yet"
        pts = _opening_points(*st["mouth"])
        if not S.head_sees(c, pts)[0]:  # an arm hides the cup from the head camera: both hands to the observation pose
            yield from S.observe_pose(c)
        yield from c.steps(SETTLE)
        share, n_px = opening_change(c.head, st["ref"], c.rgb("cam_head"), robot_mask(c.head, c.arms, c.q), pts)
        c.note("cup check", {"changed": None if share is None else round(share, 3), "px": n_px, "pours": st["pours"]})
        if share is None:
            return False, "cup opening not in view"
        return share >= FILLED, {"cup opening changed": round(share, 3)}

    def repair(c, what):
        return (yield from attempt(c, st, p_src, p_dst))

    yield from S.work_until_done(ctx, check, repair)


SCRIPT = pour_liquid
