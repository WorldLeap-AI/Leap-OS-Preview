"""pick_from_conveyor_by_image: the script's own judgement of its result (for skills.work_until_done), and the look into the basket.

The script's work is done when
  - the basket is held up: the right hand's fingers are still closed on the handle's bar (gripper reading), and
  - the last thing the left hand let go over the basket is in it: right after the release the left wrist camera, then just over the
    basket's free half, looks down into it, and a SAM 3 mask lies inside the free half's opening (projected from the basket's measured
    rim and the hold the right hand keeps), and
  - nothing still on the belt or coming up it matches the board's photo better than that thing did when it was let go (the same
    likeness the target choice uses: the head camera's views, and the look up the belt where it is linked to them).
When it is not done the script goes on with the work: it watches the belt and catches the best match left.
Inputs: the left wrist camera's RGB, the gripper readings, the robot model and calibration, SAM 3, the appearance features the target
choice already uses. Nothing from assets, layouts or the simulator; nothing reads whether, or for how long, the episode is running.
"""

from __future__ import annotations

import cv2
import numpy as np

from .. import calib, seg as SG
from . import _pick_from_conveyor_by_image_see as V

LEFT, RIGHT = 0, 1
IN_SHARE = 0.6  # [src:hand-set] share of a mask's pixels that must lie inside the opening's outline for the thing to be in the basket
FLOOR_SHARE = 0.8  # [src:hand-set] a mask as large as this share of the opening's outline is the basket's own floor, not a thing in it
MIN_AREA = 300  # [src:hand-set] px: smaller masks are specks (the same floor as the looks from above at things on the belt)
MIN_SAM = 0.2  # [src:model] SAM 3 score under which a mask is not taken (the same as the looks from above at things on the belt)
MIN_OPENING = 2000  # [src:hand-set] px: an opening that projects smaller than this is not (enough) in the wrist image to judge from


def opening(bu):
    """The four corners (world, at the measured rim height) of the basket's free half as the right hand holds it: around the free
    half's centre, `room` (half-lengths along the basket and across it, from its measured footprint) either way."""
    d = np.asarray(bu["d"], dtype=np.float64)[:2]
    d = d / (np.linalg.norm(d) + 1e-9)
    n = np.array([-d[1], d[0]])
    F = np.asarray(bu["free"], dtype=np.float64)[:2]
    a, b = bu["room"]
    return np.array([[*(F + sa * a * d + sb * b * n), float(bu["rim_z"])] for sa, sb in ((1, 1), (1, -1), (-1, -1), (-1, 1))])


def basket_look_job(wcam, wrgb, wself, corners, prompts, photo_desc=None):
    """Is there a thing in the basket's free half? SAM 3 masks in the wrist image (the robot's own fingers left out) that lie inside
    the opening's projected outline and are smaller than its floor. -> dict: found True / False, or None when the opening is not in
    view; for the best such mask its SAM score, area, inside share and (for the record) its likeness to the photo."""
    H, W = wrgb.shape[:2]
    u, v, d = wcam.project(np.asarray(corners, dtype=np.float64))
    if not (d > 0.05).all():
        return {"found": None, "why": "the opening is behind the camera"}
    om = np.zeros((H, W), np.uint8)
    cv2.fillPoly(om, [np.stack((u, v), 1).round().astype(np.int32)], 1)
    om = om.astype(bool)
    if wself is not None:
        om &= ~wself
    oa = int(om.sum())
    if oa < MIN_OPENING:
        return {"found": None, "why": "the opening is not in the wrist image", "opening_px": oa}
    res = SG.segmenter().many(wrgb, list(prompts), 0.1, 150)
    best = None
    for p in prompts:
        sc, ms = res[p]
        for s_, m in zip(sc, ms):
            if wself is not None:
                m = m & ~wself
            a = int(m.sum())
            if s_ < MIN_SAM or a < MIN_AREA or a > FLOOR_SHARE * oa:
                continue
            inside = float((m & om).sum()) / a
            if inside < IN_SHARE:
                continue
            if best is None or s_ > best["s"]:
                best = {"s": float(s_), "area": a, "inside": inside, "prompt": p, "m": m}
    out = {"opening_px": oa}
    if best is None:
        return dict(out, found=False)
    out.update(found=True, sam=round(best["s"], 3), area=best["area"], inside=round(best["inside"], 2), prompt=best["prompt"])
    if photo_desc is not None:
        out["photo_sim"] = round(V.similarity(photo_desc, V.describe(wrgb, best["m"]))["total"], 3)
    return out


# [src:calib] where the wrist camera can be held to look down into the opening (robot model, from the release poses of dev runs): its
# height over the opening's middle, how far towards the robot (-y) and how far along the belt (-x) from it, in the order tried
VIEWS = ((0.15, 0.08, 0.0), (0.15, 0.15, 0.0), (0.20, 0.15, 0.0), (0.20, 0.08, -0.08), (0.25, 0.15, -0.08))


def _view_pose(rig, corners, q_near):
    """Joints that hold the left wrist camera over the opening looking down at its middle, the nearest to q_near of the rolls tried. -> q or None."""
    mid = np.asarray(corners, dtype=np.float64).mean(0)
    aim = mid - np.array([0.0, 0.0, 0.03])
    for up, back, side in VIEWS:
        got = rig.solve_view(LEFT, mid + np.array([side, -back, up]), aim, q_near, rolls=(0.0, 0.8, -0.8, 1.57, -1.57, 3.14))
        if got is not None:
            return got[0]
    return None


def look_in(ctx, B):
    """The look into the basket: from where the left hand is (right after a release, just over the free half); if the opening is not
    in the wrist image from there, from a pose over it looking down. -> the job's dict."""
    from ..motion import JointMove
    from ..skills import wrist_self_mask

    if B.basket_up is None:
        return {"found": None, "why": "the basket is not up"}
    corners = opening(B.basket_up)
    got = None
    for k in range(2):
        wcam = ctx.wrist_cam(LEFT)
        wrgb = ctx.rgb(calib.WRIST_NAMES[LEFT]).copy()
        got = yield from ctx.call(basket_look_job, wcam, wrgb, wrist_self_mask(ctx, LEFT), corners, list(B.item_prompts),
                                  B.photo.desc if B.photo is not None else None)
        ctx.note("L look into the basket", got)
        if got.get("found") is not None or k == 1:
            break
        q = yield from ctx.call(_view_pose, ctx.rig, corners, ctx.q[LEFT].clone(), pool="cpu")
        if q is None:
            ctx.note("L no pose to look into the basket")
            break
        yield from ctx.run({LEFT: JointMove(q, 1.0, v=0.13, tol=0.02, cap=40, what="basket_look")})
    return got


def match_of(B, tr):
    """A track's likeness to the board's photo as the target choice weighs it: the head views' score, averaged with the look up the
    belt's score where the two are linked. -> float or None."""
    if tr is None:
        return None
    photo = B.photo.desc if B.photo is not None else None
    s_head = B.score(tr)
    up = getattr(B, "up", None)
    th = up.of_track(tr.id) if up is not None else None
    s_up = up.score(th, photo) if th is not None else None
    got = [s for s in (s_head, s_up) if s is not None]
    return float(np.mean(got)) if got else None


def check(ctx, B, held_bar, lead):
    """The script's judgement for skills.work_until_done -> (done, what). It only looks (its last look into the basket, the gripper
    readings, the target choice's table of what is still on the belt); it never moves anything.
    held_bar: the gripper reading over which the right hand holds the bar; lead: how much better a thing on the belt must match the
    photo than the one in the basket to be the one to fetch (the margin the target choice itself waits by)."""
    if ctx.result.get("basket") != "held" or float(ctx.grip[RIGHT]) <= held_bar:
        return False, "the basket is not held"
    got = B.dropped
    if got is None:
        return False, "nothing let go over the basket yet"
    if not (got.get("look") or {}).get("found"):
        return False, "nothing seen in the basket after the last release"
    s0 = got.get("match")
    # the target choice's last table: everything still catchable or still coming (it may still hold the thing let go: not that one)
    rows = [r for r in (getattr(B.up, "table", None) or []) if r.get("track") is None or r.get("track") != got.get("tid")]
    better = [r for r in rows if s0 is not None and r.get("s") is not None and r["s"] > s0 + lead]
    if better:
        return False, f"a better match is on the belt ({better[0]['s']:.3f} against {s0:.3f})"
    return True, None
