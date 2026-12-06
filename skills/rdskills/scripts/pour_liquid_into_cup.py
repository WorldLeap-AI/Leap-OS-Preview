"""'Pour the <liquid> from the <bottle> into the <cup>.' (pour_liquid_into_cup, standard and random: one script, one code path).

The manner of the official human demonstrations: the hand on the bottle's side takes the bottle from the side with its fingers level,
lifts it, carries it upright to beside the cup and rolls about its own pointing direction, so the bottle tips sideways over the cup's
mouth; it waits there for the liquid to run out, rolls back upright, stands the bottle back where it was and goes home.

Everything comes from the cameras and the robot model: the bottle (axis, height, width where it is held) and the cup (mouth centre,
radius, rim height) are visual hulls from the head image plus a low and a top wrist look; the cup's mouth is the round part of its
outline seen from above. Category priors only (a filled bottle is held about a third of the way up; liquid leaves a bottle past about
110 deg). The pouring motion is rdskills.pouring's plan (carry, tip, wait, roll back).
"""

import numpy as np

from .. import calib, pouring as PR, skills as S
from ..ground import phrase_prompts, script
from . import _pour_liquid_into_cup_geom as PG
from . import _pour_liquid_into_cup_pour as PP

TZ = calib.TABLE_Z
BOTTLE_LOOKS = ("low", "top")
PRE_D = 0.08  # the pre-grasp this far back along the approach (further back leaves fewer reachable headings near the robot)
PATTERN = r"^pour the (?P<stuff>[\w\- ]+?) from the (?P<src>[\w\- ]+?) into the (?P<dst>[\w\- ]+?)\.?$"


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


def _give_up(ctx, why):
    ctx.result["fail"] = why
    yield from S.go_home(ctx)
    yield from S.hold(ctx)


@script(PATTERN)
def pour_liquid(ctx, stuff, src, dst):
    p_src, p_dst = phrase_prompts(src), phrase_prompts(dst)
    yield from S.observe_pose(ctx)
    f_src = yield from S.see(ctx, p_src, threshold=0.2)
    f_dst = yield from S.see(ctx, p_dst, threshold=0.2)
    yield from S.scene(ctx)
    src_f = _pick_source(f_src or [])
    dst_f = _pick_target(f_dst or [], src_f) if src_f is not None else None
    if src_f is None or dst_f is None:
        yield from _give_up(ctx, "source or target not found")
    a_src = 1 if src_f.xy[0] > 0 else 0
    a_dst = 1 - a_src
    # both looks at once (one arm each) when the two are far enough apart for the arms not to meet; otherwise one after the other
    if abs(src_f.xy[0] - dst_f.xy[0]) > 0.16:
        e_src, e_dst = yield from ctx.parallel(S.inspect(ctx, src_f, p_src, looks=BOTTLE_LOOKS, arm=a_src, only_arm=True),
                                               S.inspect(ctx, dst_f, p_dst, looks=("low", "top"), arm=a_dst, only_arm=True))
    else:
        e_src = yield from S.inspect(ctx, src_f, p_src, looks=BOTTLE_LOOKS, arm=a_src)
        e_dst = yield from S.inspect(ctx, dst_f, p_dst, looks=("low", "top"), arm=a_dst)
    if e_src is None or not e_src.ok or e_dst is None or not e_dst.ok:
        yield from _give_up(ctx, "no estimate")
    m = PG.mouth_of(e_dst)
    if m is None:
        yield from _give_up(ctx, "no mouth")
    mouth_c, mouth_r, minfo = m
    rim = np.array([mouth_c[0], mouth_c[1], TZ + e_dst.height])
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
        yield from _give_up(ctx, "source too wide for a side grasp")
    cands = PG.order_side_grasps(cands, PG.pour_heading(b_c, mouth_c))
    _, other = S.obstacles_except(ctx, src_f.mask)
    # the bottle itself is an obstacle on the way to the pre-grasp (the hand comes from its top look, right above a 20 cm bottle)
    body = PG.cylinder_points(b_c, b_r + 0.004, e_src.height)
    # the hand that looked at the cup goes home first (out of the way of the bottle on its way to the cup) while the other one grasps
    held, _ = yield from ctx.parallel(S.pick(ctx, e_src, arm=a_src, cands=cands, lift=0.03, retries=1, other_mask=other, obstacles=body, pre_d=PRE_D, only_arm=True),
                                      S.go_home(ctx, arms=(a_dst,)))
    if held is None:
        yield from _give_up(ctx, "source not grasped")
    ctx.result["arm"] = held.arm
    t0 = ctx.t
    pl = yield from PP.pour(ctx, held, rim, float(mouth_r), mouth_src)
    ctx.result["poured"] = pl is not None
    ctx.result["pour_steps"] = ctx.t - t0
    if pl is not None:  # still running: the check on the way back failed; tip part way and back for another check
        yield from PP.tip_again(ctx, held, pl)
    yield from PR.put_back(ctx, held)
    yield from S.go_home(ctx)
    yield from S.hold(ctx)


SCRIPT = pour_liquid
