"""'Fold the clothes neatly.' (fold_clothes, standard and random): a long-sleeved top lies flat on the table. Find it and its parts in
the head image (no templates: its outline's own symmetry and shape, and SAM 3 for the garment and part words), then fold it the way
people do: each cuff onto the opposite chest, then the hem over onto the shoulders, both hands back to where they started.
Everything comes from the instruction, the images and the joint readings."""

import math

from .. import skills as S
from ..cameras import robot_mask
from ..ground import script
from . import _fold_clothes_move as FM
from . import _fold_clothes_see as FS


def _look(ctx, noun):
    rgb = ctx.rgb("cam_head").copy()
    rm = robot_mask(ctx.head, ctx.arms, ctx.q)
    g, m = yield from ctx.call(FS.find_garment, ctx.head, rgb, (noun,), rm)
    kp = {k: [round(float(v[0]), 3), round(float(v[1]), 3)] for k, v in g.kp.items()}
    ctx.note("garment", g.ok, round(math.degrees(g.yaw), 1), {k: v for k, v in g.info.items()}, kp)
    if ctx.shell.hook:
        ctx.shell.hook("garment", ctx, {"rgb": rgb, "kp": g.kp, "yaw": g.yaw, "extra": {"mask": m if m is not None else 0}})
    return g


@script(r"\bfold (?:the |these |this |a )?(?P<noun>clothes|clothing|garments?|shirts?|t-shirts?|tops?|sweaters?)\b")
def fold_garment(ctx, noun):
    yield from S.observe_pose(ctx)  # both hands up and back: the head camera sees the whole garment
    g = yield from _look(ctx, noun)
    if not g.ok:  # once more (a fresh image) before giving up
        yield from ctx.steps(3)
        g = yield from _look(ctx, noun)
    if not g.ok:
        ctx.result["fail"] = "garment not found: " + str(g.info.get("why", g.info))
        yield from S.go_home(ctx)
        yield from S.hold(ctx)
    ctx.result["garment_yaw_deg"] = round(math.degrees(g.yaw), 1)
    yield from FM.fold(ctx, g)
    ctx.result["folded"] = True
    yield from FM.rechecks(ctx)
    yield from S.hold(ctx)
