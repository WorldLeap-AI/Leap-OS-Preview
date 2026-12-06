"""'Fold the clothes neatly.' (fold_clothes, standard and random): a long-sleeved top lies flat on the table. Find it and its parts in
the head image (no templates: its outline's own symmetry and shape, and SAM 3 for the garment and part words), then fold it the way
people do: each cuff onto the opposite chest, then the hem over onto the shoulders.
The end (skills.work_until_done): the script looks at the cloth again (_fold_clothes_check: the cloth in the frame of the garment
measured before folding; a fold leaves it over the upper half of the body), from a stop on the hands' way home where the head camera
sees the folded cloth past both arms. If it is folded (or the arms would hide it all the way), both hands finish their way back to
where they started and the script keeps looking from there; if a sleeve sticks out or the hem is not over, that part is redone from
points measured on the cloth now.
Everything comes from the instruction, the images and the joint readings."""

import math

import numpy as np

from .. import skills as S
from ..cameras import robot_mask
from ..ground import script
from . import _fold_clothes_check as FC
from . import _fold_clothes_move as FM
from . import _fold_clothes_see as FS

RELOOK = 3  # [src:hand-set] control steps between the two looks that have to agree before a 'not folded' verdict is acted on
SETTLE = 2  # [src:hand-set] control steps before the head image is read for the check (a fresh frame after the hands moved)


def _look(ctx, noun):
    rgb = ctx.rgb("cam_head").copy()
    rm = robot_mask(ctx.head, ctx.arms, ctx.q)
    g, m = yield from ctx.call(FS.find_garment, ctx.head, rgb, (noun,), rm)
    kp = {k: [round(float(v[0]), 3), round(float(v[1]), 3)] for k, v in g.kp.items()}
    ctx.note("garment", g.ok, round(math.degrees(g.yaw), 1), {k: v for k, v in g.info.items()}, kp)
    if ctx.shell.hook:
        ctx.shell.hook("garment", ctx, {"rgb": rgb, "kp": g.kp, "yaw": g.yaw, "extra": {"mask": m if m is not None else 0}})
    return g


def _layout(ctx, noun, g):
    rgb = ctx.rgb("cam_head").copy()
    rm = robot_mask(ctx.head, ctx.arms, ctx.q)
    lay = yield from ctx.call(FC.layout, ctx.head, rgb, (noun,), rm, g)
    return lay


@script(r"\bfold (?:the |these |this |a )?(?P<noun>clothes|clothing|garments?|shirts?|t-shirts?|tops?|sweaters?)\b")
def fold_garment(ctx, noun):
    st = ctx.mem.setdefault("fold", {"g": None, "P": None, "redo": 0})

    def first(c):
        """Look at the flat garment and fold it (sleeves, then hem); both hands end at the observation pose. -> False when the garment
        was not found."""
        yield from S.observe_pose(c)  # both hands up and back: the head camera sees the whole garment
        g = yield from _look(c, noun)
        if not g.ok:  # once more (a fresh image)
            yield from c.steps(3)
            g = yield from _look(c, noun)
        if not g.ok:
            c.result["fail"] = "garment not found: " + str(g.info.get("why", g.info))
            return False
        c.result["garment_yaw_deg"] = round(math.degrees(g.yaw), 1)
        st["g"], st["P"] = g, FM.plan(g)
        yield from FM.fold(c, g)
        c.result["folded"] = True
        return True

    def check(c):
        """Folded when no side has a sleeve out and the hem is over (FC.faults on the cloth seen now); a 'not folded' verdict needs
        two looks that agree. -> (done, {faults, layout})."""
        g = st["g"]
        if g is None:
            return False, "not folded yet"
        b = g.box
        v_fold = b["hem_v"] + 0.5 * b["h"]
        corners = np.array([np.r_[g.to_env([u, v]), FS.CLOTH_Z] for u in (b["u_l"], b["u_r"]) for v in (v_fold, b["v_top"])] + [np.r_[g.centre, FS.CLOTH_Z]])
        if not S.head_sees(c, corners)[0]:  # an arm hides the folded cloth from the head camera: both hands part of their way home
            f, q = FM.look_stop(c, corners)
            if q is None:  # hidden at every stop: no verdict without leaving the way home, so the cloth is left as it is
                return True, {"faults": None, "unsure": True, "why": "the arms hide the folded cloth"}
            c.note("look stop", f)
            yield from FM.toward_start(c, q)
        yield from c.steps(SETTLE)
        lay = yield from _layout(c, noun, g)
        bad = FC.faults(lay, g)
        c.note("fold check", FC.summary(lay), "faults", bad)
        if bad != []:  # a fault, or the garment not made out: look once more before acting on it (cloth settling, a mask off)
            yield from c.steps(RELOOK)
            lay2 = yield from _layout(c, noun, g)
            bad2 = FC.faults(lay2, g)
            c.note("fold check again", FC.summary(lay2), "faults", bad2)
            if bad is None:
                bad, lay = bad2, lay2
            elif bad2 is not None:
                bad, lay = [f for f in bad if f in bad2], lay2
        if bad is None:  # the garment is not made out in either look: nothing a repair could aim at, so it is left as it is
            return True, {"faults": None, "unsure": True}
        return (not bad), {"faults": bad, "layout": lay}

    def repair(c, what):
        if st["g"] is None:
            return (yield from first(c))
        g, P, bad, lay = st["g"], st["P"], what.get("faults"), what.get("layout")
        if not bad or lay is None:
            return False  # too little cloth seen to know what to redo: look again later
        st["redo"] += 1
        tag = "r%d_" % st["redo"]
        c.mem["fold_flags"] = set()
        if "hem" in bad:
            Ph = FC.hem_targets(lay, g, FM.HEM_IN, FM.HEM_SIDE_IN, FM.HEM_PAST)
            if Ph is None:
                return False
            yield from FM.refold_hem(c, Ph, g.ey, tag)
            return True
        side = bad[0]
        arm = 0 if side == "left" else 1
        tgt = FC.sleeve_target(lay, g, side, FM.CUFF_IN)
        if tgt is None:
            return False
        c.note("redo sleeve", side, np.round(tgt[0], 3).tolist())
        yield from FM.resleeve(c, arm, tgt[0], tgt[1], P[arm]["cuff_to"], tag)
        return True

    yield from S.work_until_done(ctx, check, repair, home=FM.home_both)


SCRIPT = fold_garment
