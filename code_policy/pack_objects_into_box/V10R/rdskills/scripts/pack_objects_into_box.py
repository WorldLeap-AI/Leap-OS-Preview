"""'Place all the objects into the box with their front sides facing left.' (pack_objects_into_box, standard and random: one script.)

1. Arms out of the head camera's view; the container named in the instruction (SAM 3) is measured with a low and a top wrist look: its
   body (wall footprint), wall height, highest point (flaps) and interior.
2. Everything else on the table is found with a generic vocabulary (names for common things; what is not in it is still found as
   "object") and named by the prompt that fits best. "All the objects" = all of them.
3. Wide things first (tallest first: they are lowered in gently), thin things last (they may rest on top: things in a box may lie on
   each other). For each: a top look (outline, long axis) and a low look from across its long axis (height profile); its front from
   common sense about its kind (a shoe's toe is its low end, a hammer's head its wide end, a toothbrush's brush its narrow end, a car's
   nose where its windshield is); the place in the box with the least drop the fingers allow; a top grasp across it chosen so that the
   hand, turned so the front faces the side the instruction names, reaches the place; carried high above the box, lowered straight
   down, let go, the hand rises before it opens. (The box is not slid first: in simulation the slide cost more than it gave.)
4. A thing one arm cannot both take and put in goes via a free spot in the middle of the table (turned already) to the other arm.
5. Then the script keeps checking with the head camera whether anything is still outside the box (skills.work_until_done): if so,
   another round puts it in; once nothing is, both arms go back where they started and it keeps looking from there.
The box is light: before each placing, the head image checks that it has not moved (and the plan follows it if it has).
"""

import dataclasses
import math

import numpy as np

from .. import fronts, grasp as G, objects as O, skills as S
from ..ground import script
from . import _pack_objects_into_box_lib as P
from . import _pack_objects_into_box_par as PAR
from . import _pack_objects_into_box_rl as RL
from . import _pack_objects_into_box_check_control as CHECK, _pack_objects_into_box_check_repair as FIX
from . import _pack_objects_into_box_audit as AUD

# (p_pack) both hands at once (_round_par: looks, carries and relays in parallel, the box to one hand at a time); what that round
# leaves goes one thing after the other (_queue)
# [src:hand-set] (p_pack) a thing goes to the hand that did not take the one before it when that hand's plan costs at most this much more
# than the cheapest (plan costs: a 'slide' way instead of turning in place is +0.04, 10 deg more lean of the hand +0.015)
ALT = 0.05
# (p_pack) things whose only grasps touch the box model go first, while the box is still empty: dev (hd1 cand1, std 30), a hand coming
# down beside the box for such a grasp as the last thing jolted it and 2-3 things already in it ended out of place in 3 of 30 episodes;
# first, only the empty box moves (and the box check measures it again) (_alternate)
# (p_pack) no 'turn on the way' carries while a relay via the middle is possible (dev: 13 of 35 such carries put the thing in, the
# other ways 81-88 %, and 16 of 35 pushed the box > 25 mm): the planner is asked with no_near=True
# (p_pack) after relays: a second two-hand pass over what is still outside the box (_round_par)
# (p_pack) a relay spot is taken only when a hand can then plan the thing from there into the box (_relay_plans)
# (p_pack) a hand that holds its next thing goes through the part of the carry away from the box front (back towards the robot, the
# turn over clear ground) before its turn, and waits there (_hand)
# (p_pack) the hand that is to put a relayed thing in takes it as soon as it lies in the middle (its own things done), while the other
# hand puts down the next one (dev: before, that hand stood idle a median 190 steps in the episodes with relays) (_hand)
# (p_pack, w2h) a thing beside the box (PAR.near_box / blocks_front): the hand goes first straight above its pre-grasp, HIGH_OVER over
# the box's highest point, then down to it (PAR.grasp_and_lift high=)
HIGH_OVER = 0.05  # [src:hand-set] 5 cm over the box's highest measured point (walls or flaps)
# (o_pack) a hand that has lifted its next thing before its turn holds it while it waits (V9R put it back on the table and lifted it
# again: the old simulator's gripper loosened a little every step, RoboDojo Verified's does not, MAIN_RULINGS 41)
# (p_pack, w3d) for a thing beside the box, the hand on its side of the box is tried first (_arm_order)
# (p_pack, w3f) a hand whose next thing's turn has not come carries its relays to the middle first (they need no box) instead of
# waiting (dev hd6, cand6: in 14 of 100 episodes the relaying hand first waited ~330 steps for turns; the receiving hand then waited
# 87 steps per episode for relays to land) (_hand)


SIDES = {"left": math.pi, "right": 0.0}  # env x points to the robot's right, so "left" is -x
# [src:rl] the thing is let go this much higher than its bottom resting on the table plane would be: a placement correction, not a
# measured floor. pack_rl's exploration (e1/e2, random release-height offsets on 360 direct pick-and-places, outcome = the task's own
# conditions for the thing): placed 46 / 41 / 41 % for offsets of -1.5..0 cm / 0 / 0..+1 cm, 30 % above +1 cm; flat below +1 cm,
# so the value used since V1R (3 mm) is kept
REL_UP = 0.003
# [src:hand-set] a thing seen this near (head view, table plane) to where a measurement failed twice is that thing: nothing to measure
SAME = 0.03

# (p_fill pack_sub, patch v5b) A thing whose front rule is 'low' (fronts.FRONT_RULES: shoe, sneaker, boot, slipper; one end high, the
# other low) leaves the two fingers in the carry in two ways (MAIN_RULINGS 16, seen in sub-step logs of shoe carries): pads closing
# high on the sloping upper squeeze it out downward, and a closing line off its centre of mass is a hinge (the end beyond it swings
# down: a grasp 8.6 % of the length toward the toe swung 79 deg). Structure (chosen from development runs; a slip is the script's own
# gripper reading): grasps low on the thing and near the hull's centroid. The grasp
# search keeps only the shallowest depth of each closing line, so the deep, low variants are added (_tall_candidates); every top grasp
# across keeps its own cost and is charged LOW_TIP_W per metre of its fingertips' height above the table and LOW_FRONT_W per unit of
# its closing line's offset toward the measured front from the hull's centroid (the mean of its voxels), as a share of the length
# (height only when no front was measured). The two weights are hand-set; the rule was kept on task outcome in class-level pairs
# (shoe-only short episodes, same layouts, the shoe in the box at the end; pack_sub/patch_v5b/EVIDENCE.md).
LOW_TIP_W = 30.0  # [src:hand-set] cost per metre of fingertip height (0.3 per cm: above the planner's usual cost spread between grasps of one thing)
LOW_FRONT_W = 10.0  # [src:hand-set] cost per unit share of the length toward the front (0.6 at 6 %)


def _low_cost(e, cands, front):
    """(p_fill pack_sub) The grasps of a thing whose front rule is 'low', each charged as above (info: tall_pen; tall_share = its
    closing line's offset from the hull centroid toward the front as a share of the length, None without a front)."""
    L = max(float(e.size[0]), 1e-6)
    pts = np.asarray(e.points, dtype=np.float64)
    cen = pts[:, :2].mean(0) if len(pts) >= 30 else np.asarray(e.centre[:2], dtype=np.float64)
    d = None if front is None else np.array([math.cos(front), math.sin(front)])
    out = []
    for g in cands:
        sh = None if d is None else float((np.asarray(g.pos[:2], dtype=np.float64) - cen) @ d) / L
        pen = LOW_TIP_W * max(0.0, float(g.zt)) + LOW_FRONT_W * max(0.0, sh or 0.0)
        out.append(dataclasses.replace(g, cost=float(g.cost) + pen, info=dict(g.info, tall_pen=round(pen, 3), tall_share=None if sh is None else round(sh, 3))))
    return out


def _deep_rows(Pl, com, max_n=60):
    """(p_fill pack_sub) grasp_search.grasps (the same lines through the centre of mass, the same finger, beam and taper checks) with the
    near-duplicates told apart by the fingertips' height as well: the search keeps only the cheapest depth of each line, the shallow one
    (its cost grows a little with depth), so on a tall thing the low variants never reach the planner. Points in the resting frame."""
    from .. import grasp_search as GS

    rows = []
    for phi in np.radians(np.arange(0, 180, 10)):
        u = np.array([math.cos(phi), math.sin(phi)])
        v = np.array([-math.sin(phi), math.cos(phi)])
        pu, pv = Pl[:, :2] @ u, Pl[:, :2] @ v
        cv = float(com[:2] @ v)
        ds = cv + 0.004 * np.arange(-80, 81)
        for d in ds[(ds > pv.min() + 0.003) & (ds < pv.max() - 0.003)]:
            pad = np.abs(pv - d) < GS.PAD_HALF
            if pad.sum() < 20:
                continue
            col = np.abs(pv - d) < GS.FINGER_HALF
            beam = np.abs(pv - d) < GS.BEAM_HALF_V
            ztop = float(Pl[pad, 2].max())
            for depth in (0.012, 0.018, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.06, 0.07, 0.08):
                zt = max(GS.TIP_MIN if ztop > 0.009 else GS.TIP_MIN_THIN, ztop - depth)
                zone = pad & (Pl[:, 2] >= zt) & (Pl[:, 2] <= zt + GS.PAD_H)
                if zone.sum() < 10:
                    continue
                a = col & (Pl[:, 2] >= zt) & (Pl[:, 2] <= zt + GS.FINGER_LEN)
                au = pu[a]
                hit_beam = beam & (Pl[:, 2] > zt + GS.FINGER_LEN)
                rs = GS.runs(pu[zone])
                merged = []
                for r in rs:
                    if merged:
                        gap = pad & (pu > merged[-1][1]) & (pu < r[0])
                        if (gap & (Pl[:, 2] > zt + GS.PAD_H)).any() and (gap & (Pl[:, 2] < zt)).any():
                            merged[-1] = (merged[-1][0], r[1])
                            continue
                    merged.append(r)
                for glo, ghi in merged:
                    cu = 0.5 * (glo + ghi)
                    half, clear = GS.open_half(au - cu, 0.5 * (ghi - glo))
                    if half is None:
                        continue
                    if (hit_beam & (np.abs(pu - cu) < GS.BEAM_HALF_U)).any():
                        continue
                    g = zone & (pu > glo - 1e-6) & (pu < ghi + 1e-6)
                    if g.sum() < 10:
                        continue
                    cdepth = min(GS.PAD_H, float(Pl[g, 2].max()) - zt)
                    below = pad & (Pl[:, 2] < zt) & (Pl[:, 2] > zt - GS.TAPER_DZ) & (pu > glo - 0.03) & (pu < ghi + 0.03)
                    taper = 0.0
                    if below.sum() >= 5:
                        taper = max(0.0, float(pu[below].max()) - ghi) + max(0.0, glo - float(pu[below].min()))
                    if taper > GS.TAPER_MAX:
                        continue
                    cost = (12.0 * abs(cv - d) + 3.0 * abs(float(com[:2] @ u) - cu) - 2.0 * cdepth - 0.5 * (GS.OPEN_GAP / 2 - half)
                            + 0.3 * max(0.0, ztop - zt - GS.PAD_H) + GS.TAPER_W * taper + 6.0 * max(0.0, GS.CLEAR - clear)
                            + (0.02 if ghi - glo < 0.004 else 0.0))
                    gxy = cu * u + d * v
                    rows.append((float(gxy[0]), float(gxy[1]), float(phi), zt, half, ghi - glo, cdepth, cost))
    rows.sort(key=lambda r: r[-1])
    out = []
    for r in rows:  # a spread of lines and, per line, of fingertip heights (6 mm apart)
        if any(abs(r[0] - o[0]) < 0.006 and abs(r[1] - o[1]) < 0.006 and abs((r[2] - o[2] + math.pi / 2) % math.pi - math.pi / 2) < math.radians(15)
               and abs(r[3] - o[3]) < 0.006 for o in out):
            continue
        out.append(r)
        if len(out) >= max_n:
            break
    return out


def _tall_candidates(e, max_n=60):
    """(p_fill pack_sub) Top grasps of a tall thing from _deep_rows, as grasp.candidates makes them (Grasp, env frame), cheapest first."""
    Lp = e.local()
    if len(Lp) > 12000:
        Lp = Lp[np.random.default_rng(0).choice(len(Lp), 12000, replace=False)]
    com = Lp.mean(0)
    cx, cy = e.centre
    return [G.Grasp(np.array([cx + gx, cy + gy, e.table_z + zt + G.TIP]), float(phi), float(half), float(cw), float(cost), float(zt), False, "top")
            for gx, gy, phi, zt, half, cw, depth, cost in _deep_rows(Lp, com, max_n)]


def _shallow(cands):
    """(p_fill pack_sub) The same charged grasps without the deep variants (the fallback when the deep ones crowded the planner's
    cheapest few and none of those planned)."""
    return [g for g in cands if not g.info.get("deep")]


def _scene_box(ctx, box):
    """(p_pack) The measured box - walls and the flaps standing above them - among the scene's shapes that wrist looks and approaches keep
    clear of (skills.obstacles_except takes at most 200 points of each shape, so the walls go in as several shapes). Dev: look motions
    still pushed the box in ~6 % of the episodes; the scene's own coarse shape of the box (monocular depth) misses the flaps."""
    sc = ctx.mem.get("scene")
    if box is None or sc is None:
        return
    sc[:] = [f for f in sc if not f.info.get("p_pack_box")]
    # [src:hand-set] wall points every 2 cm, checked in chunks of 200 (one mask lookup each); a chunk with fewer than 8 points left is
    # too small to count
    pts = box.wall_points(step=0.02)
    for k in range(0, len(pts), 200):
        chunk = pts[k:k + 200]
        if len(chunk) < 8:
            continue
        e = O.Estimate(points=chunk, res=0.02, centre=(float(box.centre[0]), float(box.centre[1])), size=(float(box.length), float(box.width)),
                       yaw=float(box.yaw), height=float(box.top_h))
        sc.append(S.Found(1.0, box.mask, "box (measured)", np.asarray(box.centre, dtype=np.float64), coarse=e, info={"p_pack_box": True}))


def _box_check(ctx, box, prompts, remeasure=True, wait_hidden=0, arm=None):
    """Has the box moved? Its head mask now vs when it was measured, both projected to half wall height (same camera, so the
    projection's own error cancels); skipped when an arm hides it. Moves the box (and what is in it) with it.
    remeasure=False (p_pack, inside ctx.parallel: the wrist looks of a new measurement would move both hands): a far move is not
    applied and "far" is returned. wait_hidden, arm (p_pack, inside ctx.parallel only): when the other hand hides the box from the
    head camera (it is often still leaving the box), wait up to this many steps for it to clear the view."""
    from ..cameras import robot_mask
    from ..hull import rect_of

    if box.info.get("head_rect") is None:
        return False

    def hides(q):
        return (robot_mask(ctx.head, ctx.arms, q) & box.mask).sum() > 0.04 * box.mask.sum()

    n = 0
    partial = False  # (p_pack) this hand hides part of the box: only a far move is looked for
    while hides(ctx.q):
        other = False
        if arm is not None and n < wait_hidden:
            q2 = ctx.q.clone()
            q2[arm] = ctx.shell.q_wide[arm]  # this hand out of the picture: does the other one hide it?
            other = bool(hides(q2))
        if not other:
            if arm is None:
                ctx.note("box check: skipped, an arm hides the box", n)
                return False
            partial = True
            break
        n += 1
        yield
    if n:
        ctx.note("box check: view clear after", n, "steps")
    found = yield from S.see(ctx, prompts, threshold=0.2, max_area=150000)
    if not found:
        ctx.note("box check: no container seen")
        return False
    if partial:
        # (p_pack, dev smoke w1p: all 20 skipped checks were the checking hand itself, holding its thing beside the box) the part of the
        # old box mask the arms leave in view: a box still there fills it; a box pushed far leaves it empty and is seen elsewhere.
        # [src:hand-set] at least 30 % of the old mask in view; < 30 % of that still box; a clear (score >= 0.6) container mask whose
        # outline centre is > 8 cm from the old one (the thing in the hand also hides box pixels, but does not move the box's mask)
        vis = box.mask & ~robot_mask(ctx.head, ctx.arms, ctx.q)
        if vis.sum() < 0.3 * box.mask.sum():
            ctx.note("box check: skipped, an arm hides the box", n)
            return False
        f = max(found[:3], key=lambda f: (f.mask & vis).sum())
        if (f.mask & vis).sum() >= 0.3 * vis.sum():
            ctx.note("box check: partly hidden, the box is still there")
            return False
        g = found[0]
        Qg = ctx.head.mask_points_on_plane(g.mask, P.TZ + 0.5 * box.wall_h)
        Qg = Qg[np.isfinite(Qg).all(1)]
        (cxg, cyg), _, _ = rect_of(Qg[:, :2]) if len(Qg) >= 30 else ((np.nan, np.nan), None, None)
        dg = float(np.hypot(cxg - box.info["head_rect"][0][0], cyg - box.info["head_rect"][0][1]))
        if g.score < 0.6 or not dg > 0.08:
            ctx.note("box check: partly hidden, nothing clear", round(float(g.score), 2), round(dg, 3) if np.isfinite(dg) else None)
            return False
        ctx.note("box check: partly hidden, the box is seen elsewhere", round(float(g.score), 2), round(dg, 3))
        if not remeasure:
            ctx.note("box moved far: not measured here", round(dg, 3))
            return "far"
        ok = yield from _remeasure(ctx, box, g, prompts)
        return bool(ok)
    f = max(found[:3], key=lambda f: (f.mask & box.mask).sum())
    gone = False  # (p_pack) the head view says the box is not where it was measured
    if (f.mask & box.mask).sum() < 0.3 * box.mask.sum():
        # (p_pack) nothing where the box was: it may have been pushed far (dev: a carry pushed one 20 cm and every later thing was put
        # where it had stood). A clear container mask elsewhere means it was.
        # [src:hand-set] score >= 0.6; its area is not compared with the old mask's (a box pushed away or turned, or partly behind the
        # held thing, changes it: dev, a box pushed 28 cm read 0.55 of the old area and was kept where it had been)
        g = found[0]
        ratio = float(g.mask.sum()) / max(float(box.mask.sum()), 1.0)
        if g.score < 0.6:
            ctx.note("box check: no mask where it was, no clear container elsewhere", round(float(g.score), 2), round(ratio, 2))
            return False
        f = g
        gone = True
        ctx.note("box check: no mask where it was, the container is seen elsewhere", round(float(g.score), 2), round(ratio, 2))
    Q = ctx.head.mask_points_on_plane(f.mask, P.TZ + 0.5 * box.wall_h)
    Q = Q[np.isfinite(Q).all(1)]
    (cx, cy), (lo, sh), yaw = rect_of(Q[:, :2])
    (cx0, cy0), (lo0, sh0), yaw0 = box.info["head_rect"]
    dc = np.array([cx - cx0, cy - cy0])
    dyaw = P.wrap(4 * (yaw - yaw0)) / 4  # a near-square outline: its long side can swap
    if np.linalg.norm(dc) < 0.012 and abs(math.degrees(dyaw)) < 4.0:
        return False
    far = np.linalg.norm(dc) > 0.04 or abs(math.degrees(dyaw)) > 10.0
    if abs(lo * sh - lo0 * sh0) > 0.35 * lo0 * sh0 or f.score < 0.6:  # not a clear view of the same box
        ctx.note("box check: no match", np.round(dc, 3).tolist(), round(lo * sh / max(lo0 * sh0, 1e-6), 2))
        # (p_pack) an outline that no longer matches and lies well away from the old one, or no mask where the box was: measure the
        # box again rather than keep the old pose [src:common-sense] (dev: such checks came after real pushes of 4-28 cm, and every
        # later thing went where the box had stood); a small unclear change keeps what we had, as before
        if not (gone or far):
            return False
        far = unclear = True
    else:
        unclear = False
    if far:  # pushed far: measure it again (what is in it moved with it)
        if not remeasure:  # (p_pack, inside ctx.parallel) left to the caller: the head view alone is not trusted that far
            ctx.note("box moved far: not measured here", np.round(dc, 3).tolist(), round(math.degrees(dyaw), 1))
            return "far"
        ctx.note("box moved far: measuring again", np.round(dc, 3).tolist(), round(math.degrees(dyaw), 1))
        ok = yield from _remeasure(ctx, box, f, prompts)
        if ok:
            return True
        if unclear:  # (p_pack) no new measurement and an outline that does not match: the head view's shift is not applied
            ctx.note("box check: could not measure it again")
            return False
    box.centre = box.centre + dc
    box.yaw = (box.yaw + dyaw + math.pi / 2) % math.pi - math.pi / 2
    box.points = box.points + np.r_[dc, 0.0]
    box.mask = f.mask
    box.info["head_rect"] = ((cx, cy), (lo, sh), yaw)
    ctx.note("box moved", np.round(dc, 4).tolist(), round(math.degrees(dyaw), 1))
    return True


def _remeasure(ctx, box, f, prompts):
    """Measure the box again (same looks as at the start) from its head mask f; what was put in moves with it (box frame)."""
    from ..hull import rect_of

    est = yield from P.measure_box(ctx, f, prompts)
    if est is None or not est.ok:
        return False
    nb = P.box_of(est)
    box.centre, box.yaw, box.length, box.width, box.wall_h, box.top_h = nb.centre, nb.yaw, nb.length, nb.width, nb.wall_h, nb.top_h
    box.s_in, box.t_in, box.points, box.mask = nb.s_in, nb.t_in, nb.points, f.mask
    Q = ctx.head.mask_points_on_plane(f.mask, P.TZ + 0.5 * box.wall_h)
    Q = Q[np.isfinite(Q).all(1)]
    box.info.update({k: v for k, v in nb.info.items()}, head_rect=rect_of(Q[:, :2]))
    ctx.note("box", {k: v for k, v in box.info.items() if k != "head_rect"})
    return True


def _box_track(ctx, box, prompts):
    """(pack_rl round 2) Where is the box now? Asked before each thing and each round, with both arms out of the head camera's view.
    In simulation the box had been knocked away before more than half of the placements that ended outside it, and the check after
    the wrist looks (_box_check) had kept the old place: it is skipped when an arm hides the old mask and refuses a box whose mask
    overlaps the old one by less than 30 % - a box that has moved far. Here: the best mask of the container in the head image; a small
    shift is applied as there; anything else (moved far, turned, looking different) is measured again where it stands."""
    from ..hull import rect_of

    if box.info.get("head_rect") is None:
        return False
    if any(float((ctx.q[a] - ctx.shell.q_wide[a]).abs().max()) > 0.06 for a in (0, 1)):
        yield from S.observe_pose(ctx)
    found = yield from S.see(ctx, prompts, threshold=0.2, max_area=150000)
    if not found:
        ctx.note("box track: not seen")
        return False
    f = found[0]
    Q = ctx.head.mask_points_on_plane(f.mask, P.TZ + 0.5 * box.wall_h)
    Q = Q[np.isfinite(Q).all(1)]
    if len(Q) < 30:
        return False
    (cx, cy), (lo, sh), yaw = rect_of(Q[:, :2])
    (cx0, cy0), (lo0, sh0), yaw0 = box.info["head_rect"]
    dc = np.array([cx - cx0, cy - cy0])
    dyaw = P.wrap(4 * (yaw - yaw0)) / 4  # a near-square outline: its long side can swap
    d, a = float(np.linalg.norm(dc)), abs(math.degrees(dyaw))
    if d < 0.012 and a < 4.0:
        return False
    same = abs(lo * sh - lo0 * sh0) <= 0.35 * lo0 * sh0 and f.score >= 0.6
    near = (d <= 0.06 and a <= 12.0) if RL.switch(ctx, "track2") else (d <= 0.04 and a <= 10.0)  # [src:hand-set] head-only shifts up to 4 cm / 10 deg (6 cm / 12 deg in the track2 mode)
    if same and near:
        box.centre = box.centre + dc
        box.yaw = (box.yaw + dyaw + math.pi / 2) % math.pi - math.pi / 2
        box.points = box.points + np.r_[dc, 0.0]
        box.mask = f.mask
        box.info["head_rect"] = ((cx, cy), (lo, sh), yaw)
        ctx.note("box track: moved", np.round(dc, 4).tolist(), round(math.degrees(dyaw), 1))
        return True
    was = (float(box.length), float(box.width), float(box.wall_h))
    keep = (box.centre.copy(), float(box.yaw), float(box.length), float(box.width), float(box.wall_h), float(box.top_h), float(box.s_in), float(box.t_in), box.points.copy(), dict(box.info))
    ctx.note("box track: moved far, measuring again", np.round(dc, 3).tolist(), round(math.degrees(dyaw), 1), round(float(f.score), 2),
             round(lo * sh / max(lo0 * sh0, 1e-6), 2))
    ok = yield from _remeasure(ctx, box, f, prompts)
    if not ok:
        ctx.note("box track: could not measure it again")
        return False
    if RL.switch(ctx, "track2") and same and float(np.linalg.norm(box.centre - (keep[0] + dc))) > 0.08:
        # the two wrist looks put it far from where the head camera sees it (seen once: 36 cm off): keep the old shape, moved as the head saw
        ctx.note("box track: the new measure disagrees with the head view, shape kept", np.round(box.centre, 3).tolist(), np.round(keep[0] + dc, 3).tolist())
        box.centre, box.length, box.width, box.wall_h, box.top_h, box.s_in, box.t_in = keep[0] + dc, keep[2], keep[3], keep[4], keep[5], keep[6], keep[7]
        box.yaw = (keep[1] + dyaw + math.pi / 2) % math.pi - math.pi / 2
        box.points = keep[8] + np.r_[dc, 0.0]
        box.info.update({k: v for k, v in keep[9].items() if k != "head_rect"})
        return True
    odd = abs(box.length - was[0]) > 0.25 * was[0] or abs(box.width - was[1]) > 0.25 * was[1] or abs(box.wall_h - was[2]) > 0.3 * was[2]
    box.info["odd"] = bool(odd)
    if odd:
        ctx.note("box track: it looks different now (tipped?)", [round(v, 3) for v in was], [round(float(box.length), 3), round(float(box.width), 3), round(float(box.wall_h), 3)])
    return True


def _find_box(ctx, prompts):
    from ..hull import rect_of

    found = yield from S.see(ctx, prompts, threshold=0.2, max_area=150000)
    yield from S.scene(ctx)
    if not found:
        return None
    f = found[0]
    est = yield from P.measure_box(ctx, f, prompts)
    if est is None or not est.ok:
        est = yield from S.inspect(ctx, f, prompts, looks=("low", "top"))
    if est is None or not est.ok:
        return None
    if ctx.shell.hook:
        ctx.shell.hook("estimate", ctx, {"est": est, "found": f})
    box = P.box_of(est)
    box.mask = f.mask
    Q = ctx.head.mask_points_on_plane(f.mask, P.TZ + 0.5 * box.wall_h)
    Q = Q[np.isfinite(Q).all(1)]
    box.info["head_rect"] = rect_of(Q[:, :2])
    ctx.note("box", {k: v for k, v in box.info.items() if k != "head_rect"})
    return box


def _things(ctx, box, container):
    """Everything on the table that is not the box or in it: [Found] with .info['kind'] (the vocabulary word that named it)."""
    vocab = [w for w in fronts.FRONT_RULES if container.lower() not in w]
    prompts = vocab + list(fronts.GENERIC)
    weights = [1.0] * len(vocab) + [0.6] * len(fronts.GENERIC)
    found = yield from S.see(ctx, prompts, threshold=0.3, weights=weights, max_area=40000)
    from ..cameras import robot_mask
    from ..hull import dil

    near_robot = dil(robot_mask(ctx.head, ctx.arms, ctx.q), 8)  # what is left of the robot's own hands after masking is not a thing
    out = []
    for f in found:
        if (f.mask & near_robot).sum() > 0.08 * f.mask.sum():
            continue
        if f.prompt in fronts.GENERIC and f.score < 0.5 * 0.6:
            continue
        if box is not None:
            if (f.mask & box.mask).sum() > 0.3 * f.mask.sum():
                continue
            s, t = box.frame(f.xy[:2])
            if abs(s) < 0.5 * box.length and abs(t) < 0.5 * box.width:
                continue
        f.info["kind"] = f.prompt
        out.append(f)
    return out


def _order(ctx, things):
    """Wide things first, the tallest of them first; then the thin ones, widest first (coarse shapes, no motion)."""
    ests = yield from S.estimate_all(ctx, things)
    keyed = []
    for f, e in zip(things, ests):
        w = e.size[1] if e.ok else 0.03
        h = e.height if e.ok else 0.03
        f.info["wide"] = bool(w > 0.045)
        keyed.append(((0 if w > 0.045 else 1), -h if w > 0.045 else -w, f))
    keyed.sort(key=lambda k: (k[0], k[1]))
    return [k[2] for k in keyed]


def _target_front(box, want):
    """The direction along the box's long side nearest the heading the instruction wants the fronts to face."""
    a, b = box.yaw, box.yaw + math.pi
    return a if abs(P.wrap(a - want)) <= abs(P.wrap(b - want)) else P.wrap(b)


def _walls_and_others(ctx, box, mask):
    walls = box.wall_points()
    others, _ = S.obstacles_except(ctx, mask)
    if len(others):  # the box's own coarse shape is not an obstacle for the pre-grasp (its walls are, separately)
        f = box.frame(others[:, :2])
        keep = ~((np.abs(f[:, 0]) < 0.5 * box.length + 0.06) & (np.abs(f[:, 1]) < 0.5 * box.width + 0.03))
        others = others[keep]
    return walls, others


def _away(ctx, arm, box, kn=None):
    """After letting go in the box: the hand straight back towards the robot (away from the near wall) and a little up, then to the
    observation pose. Joint moves that start low in front of a box can swing the hand through it (seen: the box pushed 20 cm)."""
    from ..motion import Line

    p, R = ctx.arms.fk(arm, ctx.q[arm])
    p = p.numpy().astype(np.float64)
    _, et = P.axes(box.yaw)
    q1 = p + np.r_[-0.07 * et, 0.03]
    fe = RL.gain(kn, "v_exit", 0.5)
    m = Line(ctx.arms, arm, ctx.q[arm], p, q1, R, 1.0, v=0.015 * fe, lim=min(0.09, 0.06 * fe), cap=30, what="away")
    if m.ok:
        yield from ctx.run({arm: m}, "away")
    yield from S.retreat(ctx, arm, v=min(0.19, 0.13 * RL.gain(kn, "v_exit", 0.3)))


def _measure_front(ctx, f, arm=None):
    """The thing's shape and which way its front points (or the cached ones: measured before and not touched since). arm: only that
    hand looks (inside ctx.parallel). -> (est, front, finfo); est None when no estimate could be made."""
    kind = f.info.get("kind", f.prompt)
    rule = fronts.FRONT_RULES.get(kind)
    prompts = [kind] if kind not in fronts.GENERIC else [kind, "object"]
    # measured before and not touched since (it lies where the head sees it): use that again, no looks
    cache = ctx.mem.setdefault("measured", [])
    hit = next((c for c in cache if c["kind"] == kind and float(np.linalg.norm(c["xy"] - f.xy[:2])) < 0.015), None)
    if hit is not None and f.info.get("front_hint") is None:
        est, front, finfo = hit["est"], hit["front"], dict(hit["finfo"], cached=True)
    else:
        # the low look from the side bounds the height (a top look alone leaves it open: handles came out 1.6 cm too tall and the
        # fingers closed above them) and gives the height profile (footwear, vehicles); widths and parts come from the top look
        side = True
        est, extra = yield from P.measure(ctx, f, prompts, side_look=side, arm=arm)
        if est is None or not est.ok:
            ctx.mem.setdefault("pack_no_est", []).append((float(f.xy[0]), float(f.xy[1])))
            return None, None, None
        if ctx.shell.hook:
            ctx.shell.hook("pose", ctx, {"c": np.array(est.centre)})
        if f.info.get("front_hint") is not None:  # put down by the other hand with its front this way: keep that
            h = f.info["front_hint"]
            front = est.yaw if abs(P.wrap(est.yaw - h)) < math.pi / 2 else P.wrap(est.yaw + math.pi)
            finfo = {"rule": rule, "by": "hint"}
        else:
            front, finfo = yield from fronts.front_of(ctx, est, rule, extra, kind)
            if RL.front_switch(ctx):
                # (pack_rl) which end is the front: the same measurements (end widths, end heights, part votes), weighed as
                # learned from the outcomes of placements in simulation
                rule2 = rule
                if rule is None and float(est.size[0]) >= 2.5 * float(est.size[1]) and float(est.size[1]) <= 0.035:
                    rule2 = "narrow"  # a long thin thing whose name has no front rule: like a long tool
                    front, finfo = yield from fronts.front_of(ctx, est, rule2, extra, kind)
                sgn, z = RL.front_learned(rule2, finfo)
                if sgn:
                    front = P.wrap(est.yaw + (0.0 if sgn > 0 else math.pi))
                    finfo = dict(finfo, by_script=finfo.get("by"), by="learned", z=round(z, 2), front_deg=round(math.degrees(front), 1))
        cache[:] = [c for c in cache if float(np.linalg.norm(c["xy"] - f.xy[:2])) >= 0.015]
        cache.append({"kind": kind, "xy": np.asarray(f.xy[:2], dtype=float), "est": est, "front": front, "finfo": finfo})
    ctx.note("front", kind, finfo)
    return est, front, finfo


def _pack_one(ctx, f, box, want, prompts_box, done):
    """Measure, find the front, choose the place, pick, turn, put in. -> ('placed' | 'relayed' | why it failed, relay spot or None)."""
    kind = f.info.get("kind", f.prompt)
    rule = fronts.FRONT_RULES.get(kind)
    prompts = [kind] if kind not in fronts.GENERIC else [kind, "object"]
    if RL.switch(ctx, "track"):
        yield from _box_track(ctx, box, prompts_box)
    cache = ctx.mem.setdefault("measured", [])
    est, front, finfo = yield from _measure_front_r(ctx, f)
    if est is None:
        return "no estimate", None
    est.info["front_rule"] = rule  # (p_pack) the recognized kind's front rule, for the planner (lib: footwear's raised entry)
    yield from _box_check(ctx, box, prompts_box)
    goal = _target_front(box, want)
    if front is not None:
        dyaw = P.wrap(goal - front)
    else:  # no front: just lay the long axis along the box, the smaller turn
        dyaw = P.wrap(2.0 * (goal - est.yaw)) / 2.0
    L, W, H = float(est.size[0]), float(est.size[1]), float(est.height)
    half_open = 0.5 * W + 0.5 * P.FINGER_T + 0.008
    slot = P.choose_slot(box, L, W, H, half_open)
    # the learned per-item offsets on the decisions above and below (all zeros: the decisions as written here)
    s_c, t_c = (float(v) for v in box.frame(np.asarray(est.centre[:2], dtype=np.float64)))
    obs = {"kind": kind, "L": round(L, 4), "W": round(W, 4), "H": round(H, 4), "xy": np.round(est.centre[:2], 4).tolist(), "st": [round(s_c, 4), round(t_c, 4)],
           "dyaw": round(float(dyaw), 4), "front": front is not None, "box_xy": np.round(box.centre, 4).tolist(), "box_yaw": round(float(box.yaw), 4),
           "box_lw": [round(float(box.length), 4), round(float(box.width), 4)], "wall_h": round(float(box.wall_h), 4), "n_in": len(box.contents),
           "slot": [round(slot["t"], 4), round(slot["tip"], 4), round(slot["land"], 4)], "hint": f.info.get("front_hint") is not None, "rule": rule}
    kn = RL.decide(ctx, obs)
    if kn["slot_t"] != 0.0:
        lim_t = max(0.0, box.t_in - 0.5 * W)
        slot = dict(slot, t=float(np.clip(slot["t"] + 0.02 * kn["slot_t"], -lim_t, lim_t)))
        slot["tip"] = float(P.tip_height(box, 0.0, slot["t"], L, half_open))
        slot["land"] = float(P.landing(box, -0.5 * L, 0.5 * L, slot["t"] - 0.5 * W, slot["t"] + 0.5 * W)[0])
    target = box.env(slot["s"], slot["t"])
    transit = box.wall_h + 0.04 + 0.015 * kn["transit"]  # carried just over the walls (the arms do not reach much higher there; what hangs in the fingers sags)
    ctx.note("slot", kind, {k: round(v, 4) for k, v in slot.items()}, "dyaw", round(math.degrees(dyaw), 1), "target", np.round(target, 4).tolist())
    def grasps(e):
        return (yield from _grasps(ctx, e, kn, front, rule))

    cands = yield from grasps(est)
    walls, others = _walls_and_others(ctx, box, f.mask)
    cont = P.contents_points(box)
    if len(cont):
        walls = np.concatenate((walls, cont))
    order = _arm_order(est, box)
    veto = None
    if RL.switch(ctx, "nearlast") and not f.info.get("deferred") and ctx.mem.get("pack_rl_more"):
        # (pack_rl round 2) a thing whose only way is 'turn on the way' (it moved the box in half of its carries) goes after the
        # others: what is already in moves with the box, and nothing is left to put in a knocked box; its measurement is kept, no
        # second look
        veto = lambda p: p.info.get("way") == "near"  # noqa: E731
    # (p_pack) no 'turn on the way' carry when a relay is possible: such a plan is turned down here and the thing goes via the middle
    near_veto = f.info.get("front_hint") is None and P.free_spot(box, L, W, goal, _walls_and_others(ctx, box, f.mask)[1]) is not None
    if near_veto and veto is None:
        veto = lambda p: p.info.get("way") == "near"  # noqa: E731
    ok, plan, why = yield from P.pick_place(ctx, est, cands, order, dyaw, box, slot, transit, REL_UP + slot["tip"], REL_UP + slot["land"], walls, others,
                                            relook=(prompts, grasps), kn=kn, veto=veto)
    if why == "veto" and near_veto:
        ctx.note("place: 'turn on the way' turned down, relay instead")
        why = "no plan"
    elif why == "veto":
        return "deferred", None
    if plan is not None and front is not None:  # where along the thing the fingers closed (towards the front, as a share of its length)
        gd = np.asarray(plan.g.pos[:2], dtype=np.float64) - np.asarray(est.centre[:2], dtype=np.float64)
        ctx.note("pack_rl_grasp", round(float(gd[0] * math.cos(front) + gd[1] * math.sin(front)) / max(L, 1e-6), 3), round(L, 3))
    if plan is not None:  # it was grasped (or tried): it is no longer where it was measured
        cache[:] = [c for c in cache if float(np.linalg.norm(c["xy"] - f.xy[:2])) >= 0.04]
    if ok:
        yield from _away(ctx, plan.arm, box, kn)
        rest = slot["land"]
        foot = (slot["s"] - 0.5 * L, slot["s"] + 0.5 * L, slot["t"] - 0.5 * W, slot["t"] + 0.5 * W, rest + H)
        box.contents.append(foot)
        state = yield from CHECK.certify_release(ctx, box, kind, est, front, foot, want, done, finfo)
        if ctx.shell.hook:
            ctx.shell.hook("pose", ctx, {"c": np.array(target)})
        return state, None
    if why != "no plan" or f.info.get("from_table_relay") or f.info.get("front_hint") is not None:
        return str(why), None
    if RL.modes(ctx)["defer"] > 0.5 and not f.info.get("deferred") and ctx.mem.get("pack_rl_more"):
        return "deferred", None  # the other things first (pack_rl): a relay takes as long as a whole pick-and-place
    # one arm cannot both take it and put it in: put it down in the middle, already turned, for the other arm
    spots = _spread(P.free_spots(box, L, W, goal, others))
    if not spots:
        return "no relay spot", None
    for spot in spots:  # (p_pack) the next spread-out spot when the carry to one has no plan (as _relay_plans)
        ctx.note("relay via", np.round(spot, 3).tolist())
        # (p_pack) the box's walls (and what is in it) are obstacles for the relay's carry too (they were not: relay carries pushed the box)
        ok, plan, why = yield from P.pick_place(ctx, est, cands, order, dyaw, box, {"xy": spot}, transit, 0.003, 0.0, PAR.walls_now(box), others, kn=kn)
        if ok or why != "no plan" or ctx.mem.get("pick_place_tries", 0):  # (a plan that failed after a grasp try: the thing may have moved)
            break
    else:
        # (p_pack) no spot has a carry clear of the box: the first one without that check, as V7R did (dev smoke w1n: with the check
        # alone 'relay no plan' came 1.6 times per episode, hd1 cand1 without it 0.1; a push of the box is then found by the box check)
        # [src:common-sense]
        ctx.note("relay via, box not checked", np.round(spots[0], 3).tolist())
        ok, plan, why = yield from P.pick_place(ctx, est, cands, order, dyaw, box, {"xy": spots[0]}, transit, 0.003, 0.0, None, others, kn=kn)
        spot = spots[0]
    if not ok:
        return "relay " + str(why), None
    yield from S.retreat(ctx, plan.arm)
    return "table release", (spot, plan.arm)


def _queue(ctx, box, want, container, prompts_box, done, queue):
    """One thing after the other (the round as written before p_pack): relays via the middle of the table. -> how many were put in."""
    n = 0
    while queue:
        f = queue.pop(0)
        ctx.mem["pack_rl_more"] = any(not g.info.get("deferred") for g in queue)
        res, relay = yield from _pack_one(ctx, f, box, want, prompts_box, done)
        ctx.note("pack", f.info.get("kind"), res)
        if res not in ("placed", "release pending", "release observed", "deferred", "table release"):  # it could not be put in from where it lies (see outside())
            ctx.mem.setdefault("pack_failed", []).append((float(f.xy[0]), float(f.xy[1])))
        if res in ("placed", "release pending", "release observed"):
            n += 1
        elif res == "deferred":
            f.info["deferred"] = True
            queue.append(f)
        elif res == "table release":
            spot, arm = relay
            kind = f.info.get("kind", f.prompt)
            g, where = yield from _table_witness(ctx, box, kind, spot, arm)
            ctx.note("relay: witness", kind, where, np.round(spot, 3).tolist(),
                     None if g is None else np.round(g.xy[:2], 3).tolist())
            if g is not None:
                yield from S.scene(ctx)
                _scene_box(ctx, box)
                g.info["kind"] = kind
                # A transfer that is already on the middle of the table should be taken from here.
                g.info["from_table_relay"] = True
                queue.insert(0, g)
    return n


# ---------------------------------------------------------------------------------------------------------------- both hands (p_pack)


def _opposed_faces(est, cands):
    """Prefer pad patches whose measured faces meet the jaws squarely."""
    from ..holding import faces
    ranked = []
    for grasp in cands:
        shape = faces(grasp, est)
        if shape is None:
            ranked.append(grasp)
            continue
        slope = max(shape["plan"])
        # [src:hand-set] Shared opposed-face prior. A face within 15 degrees is square enough;
        # cap its cost so that reachability and the other measured grasp costs still matter.
        charge = min(0.25, 0.006 * max(0.0, slope - 15.0))
        ranked.append(dataclasses.replace(grasp, cost=grasp.cost + charge, info=dict(grasp.info, pad_faces=shape)))
    return sorted(ranked, key=lambda grasp: grasp.cost)


def _grasps(ctx, e, kn, front, rule=None):
    """Top grasps across the thing, low on it (the same choice as in _pack_one; among the low ones, on a clearly higher end's side)."""
    aim = None
    if kn.get("gu", 0.0) != 0.0 and front is not None:
        aim = np.array([e.centre[0] + kn["gu"] * float(e.size[0]) * math.cos(front), e.centre[1] + kn["gu"] * float(e.size[0]) * math.sin(front),
                        e.table_z + 0.5 * float(e.height)])
    cs = yield from ctx.call(G.candidates, e, 24 if rule == "low" else 12, False, aim=aim, pool="cpu")
    across = P.across_grasps(e, cs)
    cs = across if across else [g for g in cs if not g.side]
    low = [g for g in cs if g.zt <= max(0.006, 0.35 * float(e.height))]
    if rule == "low":  # (p_fill pack_sub) one end high: every grasp across, with the deep low variants, charged
        deep = yield from ctx.call(_tall_candidates, e, pool="cpu")
        cs = _low_cost(e, cs + [dataclasses.replace(g, info=dict(g.info, deep=True)) for g in P.across_grasps(e, deep)], front)
    else:
        cs = low if low else cs
    return (yield from ctx.call(_opposed_faces, e, cs, pool="cpu"))


def _spec(ctx, box, want, f, est, front, finfo):
    """What _pack_one decides before planning (turn, place in the box, the learned knobs), for the box as it is now."""
    kind = f.info.get("kind", f.prompt)
    rule = fronts.FRONT_RULES.get(kind)
    est.info["front_rule"] = rule  # (p_pack) the recognized kind's front rule, for the planner (lib: footwear's raised entry)
    goal = _target_front(box, want)
    dyaw = P.wrap(goal - front) if front is not None else P.wrap(2.0 * (goal - est.yaw)) / 2.0
    L, W, H = float(est.size[0]), float(est.size[1]), float(est.height)
    half_open = 0.5 * W + 0.5 * P.FINGER_T + 0.008
    slot = P.choose_slot(box, L, W, H, half_open)
    s_c, t_c = (float(v) for v in box.frame(np.asarray(est.centre[:2], dtype=np.float64)))
    obs = {"kind": kind, "L": round(L, 4), "W": round(W, 4), "H": round(H, 4), "xy": np.round(est.centre[:2], 4).tolist(), "st": [round(s_c, 4), round(t_c, 4)],
           "dyaw": round(float(dyaw), 4), "front": front is not None, "box_xy": np.round(box.centre, 4).tolist(), "box_yaw": round(float(box.yaw), 4),
           "box_lw": [round(float(box.length), 4), round(float(box.width), 4)], "wall_h": round(float(box.wall_h), 4), "n_in": len(box.contents),
           "slot": [round(slot["t"], 4), round(slot["tip"], 4), round(slot["land"], 4)], "hint": f.info.get("front_hint") is not None, "rule": rule}
    kn = RL.decide(ctx, obs)
    if kn["slot_t"] != 0.0:
        lim_t = max(0.0, box.t_in - 0.5 * W)
        slot = dict(slot, t=float(np.clip(slot["t"] + 0.02 * kn["slot_t"], -lim_t, lim_t)))
        slot["tip"] = float(P.tip_height(box, 0.0, slot["t"], L, half_open))
        slot["land"] = float(P.landing(box, -0.5 * L, 0.5 * L, slot["t"] - 0.5 * W, slot["t"] + 0.5 * W)[0])
    transit = box.wall_h + 0.04 + 0.015 * kn["transit"]
    # the next-best places across the box, tried when no grasp reaches this one (kn's slot shift is zero as deployed: then the first
    # of them is this slot)
    # [src:hand-set] other places at least 1.5 cm across from it (choose_slots' own spacing), at most 3 more plans
    alts = [sl for sl in P.choose_slots(box, L, W, H, half_open) if abs(sl["t"] - slot["t"]) >= 0.015][:3]
    # [src:measured] Longitudinal slack comes from the measured inner half-length and measured object.
    # [src:hand-set] Use three quarters of it on either side, leaving clearance from the end wall.
    offset = 0.75 * (box.s_in - 0.5 * L)
    if offset > est.res:
        for loc in [slot] + list(alts):
            for longitudinal in (offset, -offset):
                tip = P.tip_height(box, longitudinal, loc["t"], L, half_open)
                land = P.landing(box, longitudinal - 0.5 * L, longitudinal + 0.5 * L,
                                 loc["t"] - 0.5 * W, loc["t"] + 0.5 * W)[0]
                alts.append(dict(loc, s=longitudinal, tip=tip, land=land, drop=max(0.0, tip-land)))
    return {"kind": kind, "dyaw": dyaw, "L": L, "W": W, "H": H, "slot": slot, "alts": alts, "kn": kn, "transit": transit, "finfo": finfo, "front": front,
            "box": (float(box.centre[0]), float(box.centre[1]), float(box.yaw))}


def _plan_for(ctx, box, f, est, sp, cands, order, used=(), fixed=None, no_near=False):
    walls, others = _walls_and_others(ctx, box, f.mask)
    cont = P.contents_points(box)
    if len(cont):
        walls = np.concatenate((walls, cont))
    dbg = {}
    plan = yield from ctx.call(P.plan_pick_place, ctx.arms, est, cands, ctx.q.clone(), tuple(order), tuple(used), sp["dyaw"], box, sp["slot"], sp["transit"],
                               REL_UP + sp["slot"]["tip"], REL_UP + sp["slot"]["land"], walls, others, dbg=dbg, kn=sp["kn"], fixed=fixed, no_near=no_near,
                               pool="cpu")
    if plan is None and fixed is None and any(g.info.get("deep") for g in cands):
        # (p_fill pack_sub) the charged grasps may have kept the ones that plan out of the cheapest top_k: as before them
        ctx.note("place: no plan with the tall charge, again without", len(cands))
        plan = yield from ctx.call(P.plan_pick_place, ctx.arms, est, _shallow(cands), ctx.q.clone(), tuple(order), tuple(used), sp["dyaw"], box, sp["slot"],
                                   sp["transit"], REL_UP + sp["slot"]["tip"], REL_UP + sp["slot"]["land"], walls, others, dbg=dbg, kn=sp["kn"], fixed=fixed,
                                   no_near=no_near, pool="cpu")
    if plan is None:
        ctx.note("place: no plan", len(cands), "grasps", "dyaw", round(math.degrees(sp["dyaw"]), 1), dbg, "par" if fixed is None else "par fixed grasp")
    elif plan.g.info.get("tall_pen") is not None:
        ctx.note("tall grasp", {"pen": plan.g.info.get("tall_pen"), "share_c": plan.g.info.get("tall_share"), "zt": round(float(plan.g.zt), 4)})
    return plan


def _footprint(sp):
    s = sp["slot"]
    return (s["s"] - 0.5 * sp["L"], s["s"] + 0.5 * sp["L"], s["t"] - 0.5 * sp["W"], s["t"] + 0.5 * sp["W"], s["land"] + sp["H"])


def _apart(a, b):
    """Disjoint measured footprints can exchange their order when the shared box is free."""
    return a[1] <= b[0] or b[1] <= a[0] or a[3] <= b[2] or b[3] <= a[2]


def _floor_layout(box, measured, keys):
    """Fit as many separately accessible items as possible across the measured floor. Prefer taller items underneath."""
    if box.contents or len(keys) < 2:
        return list(keys), {}
    widths = {k:float(measured[k][0].size[1]) for k in keys}
    # [src:measured] keep one measured hull cell between neighbours and beside each wall
    margin = max(measured[k][0].res for k in keys)
    room = 2 * box.t_in - margin
    floor = []
    for k in sorted(keys, key=widths.get):
        if widths[k] + margin > room:
            break
        floor.append(k)
        room -= widths[k] + margin
    if len(floor) < 2:
        return list(keys), {}
    # Exchange a low item for a taller one only if their measured widths still fit.
    for k in sorted((j for j in keys if j not in floor), key=lambda j:-measured[j][0].height):
        low = min(floor, key=lambda j:measured[j][0].height)
        if measured[k][0].height > measured[low][0].height and widths[k] - widths[low] <= room:
            floor[floor.index(low)] = k
            room -= widths[k] - widths[low]
    floor = [k for k in keys if k in floor]
    gap = (2 * box.t_in - sum(widths[k] for k in floor)) / (len(floor) + 1)
    # Place from the two sides toward the middle, leaving the first two hands different lanes.
    lo, hi = -box.t_in, box.t_in
    lanes = {}
    for index,k in enumerate(floor):
        if index % 2:
            hi -= gap + widths[k]
            lanes[k] = hi + 0.5 * widths[k]
        else:
            lo += gap + widths[k]
            lanes[k] = lo - 0.5 * widths[k]
    return floor + [k for k in keys if k not in lanes], lanes


def _with_lane(box, sp, t):
    """Use a planned lateral lane only while it remains empty in the current box model."""
    L,W = sp["L"],sp["W"]
    if abs(t) + 0.5 * W > box.t_in:
        return sp
    fp = (-0.5 * L, 0.5 * L, t - 0.5 * W, t + 0.5 * W, sp["H"])
    if any(not _apart(fp, other) for other in box.contents):
        return sp
    # [src:model] physical finger width plus the same opening clearance as _spec
    tip = P.tip_height(box, 0, t, L, 0.5 * (W + P.FINGER_T) + 0.008)
    slot = dict(sp["slot"], s=0.0, t=t, land=0.0, tip=tip, drop=tip, lane=True)
    return dict(sp, slot=slot, alts=[sp["slot"]] + sp["alts"])


def _preplan(ctx, box, want, things, M, ks, lanes):
    """Plan every measured thing in the given order as if the ones before it had gone where planned. 'Turn on the way' things go after
    the others (nearlast, as _round). -> (items in order, indices with no plan for either hand)."""
    sim = dataclasses.replace(box, contents=list(box.contents))
    queue, deferred, items, none = list(ks), set(), [], []
    while queue:
        k = queue.pop(0)
        f = things[k]
        est, front, finfo = M[k]
        sp = _spec(ctx, sim, want, f, est, front, finfo)
        if k in lanes:
            sp = _with_lane(sim, sp, lanes[k])
        cands = yield from _grasps(ctx, est, sp["kn"], front, fronts.FRONT_RULES.get(sp["kind"]))
        order = _arm_order(est, sim)
        # each hand's own plan (the far hand's cost + 0.03, as one plan_pick_place call over both would weigh them); the hand that
        # did not take the thing before goes when its plan costs at most ALT more: then one hand can take the next thing while the
        # other puts one in
        plans = {}
        for sl in [None] + list(sp["alts"]):  # the best place first; another place across the box before giving it to a relay
            if sl is not None:
                sp = dict(sp, slot=sl)
            for rank, a in enumerate(order):
                pa = yield from _plan_for(ctx, sim, f, est, sp, cands, (a,), no_near=True)
                if pa is not None:
                    plans[a] = (pa.total + 0.03 * rank, pa)  # [src:hand-set] = plan_pick_place's far_arm_cost
            if plans:
                if sl is not None:
                    ctx.note("par: another place across the box", f.info.get("kind"), round(sl["t"], 3), round(sl["s"], 3))
                break
        last = items[-1]["arm"] if items else None
        plan = None
        if plans:
            best = min(plans.values(), key=lambda v: v[0])
            plan = best[1]
            alt = plans.get(1 - last) if last is not None else None
            if alt is not None and alt[1] is not plan and alt[0] <= best[0] + ALT:
                plan = alt[1]
        ctx.note("par: hands", f.info.get("kind"), {a: round(v[0], 3) for a, v in plans.items()}, "->", None if plan is None else plan.arm)
        if plan is None:
            none.append(k)
            continue
        if RL.switch(ctx, "nearlast") and k not in deferred and plan.info.get("way") == "near" and any(j not in deferred for j in queue):
            deferred.add(k)
            queue.append(k)
            continue
        items.append({"k": k, "f": f, "est": est, "front": front, "sp": sp, "plan": plan, "arm": plan.arm, "cands": cands})
        sim.contents.append(_footprint(sp))
    return items, none


def _alternate(items):
    """Within the wide things (first) and then the thin ones, take the hands in turn where the order allows (the planned hand)."""
    out = []
    for wide in (True, False):
        rest = [it for it in items if bool(it["f"].info.get("wide", False)) == wide]
        while rest:
            last = out[-1]["arm"] if out else None
            j = next((i for i, it in enumerate(rest) if it["arm"] != last), 0)
            out.append(rest.pop(j))
    # (p_pack) things whose only grasps touch the box model before the others
    out = [it for it in out if it["plan"].info.get("wall_grasp")] + [it for it in out if not it["plan"].info.get("wall_grasp")]
    return out


def _hand(ctx, arm, sh, box, want, prompts_box, done, res):
    """One hand's things, in the shared order: take it (before its turn when that is in nobody's way: held over where it lay), wait for
    its turn and the box, check the box, plan the carry again if the box or what is in it changed, put it in, out of the box, on to the
    next. Ends parked (the observation pose)."""
    mine = [sh.items[k] for k in sh.order if sh.items[k]["arm"] == arm]

    def ahead_free(k):
        """(w3g) Thing k may go before its turn: nobody else has the box, and every earlier unfinished thing is the other hand's,
        not in its fingers, no box-touching grasp, and planned to lie apart from k in the box."""
        if sh.abort or sh.lock not in (None, arm) or k not in sh.order:
            return False
        fk = _footprint(sh.items[k]["sp"])
        for j in sh.order[: sh.order.index(k)]:
            if j in sh.finished:
                continue
            o = sh.items[j]
            if o["arm"] == arm or j in sh.held or o["plan"].info.get("wall_grasp") or not _apart(fk, _footprint(o["sp"])):
                return False
        return True

    def go_now(k):
        # Holding the box reservation commits the earlier grant. An earlier item cannot finish
        # in the box while this hand keeps the reservation and waits for its turn again.
        return sh.lock == arm or sh.my_turn(k) or ahead_free(k)

    def one(it):
        """One thing of this hand, from taking it to out of the box. -> 'abort' when the box was pushed far (the rest goes one after the
        other, after a new measurement of the box)."""
        k, f, est, sp = it["k"], it["f"], it["est"], it["sp"]
        kind = sp["kind"]
        prompts = [kind] if kind not in fronts.GENERIC else [kind, "object"]
        pt = np.r_[est.centre[:2], P.TZ + 0.12]
        it["near"] = near = PAR.near_box(box, est) or PAR.blocks_front(box, pt)
        earlier = [j for j in sh.order[: sh.order.index(k)] if j not in sh.finished and sh.items[j]["arm"] != arm]
        # [src:hand-set] early only when it lies D_ARM and 5 cm more from every earlier thing of the other hand (hands apart, with room)
        def starts_apart():
            return all(j in sh.finished or float(np.linalg.norm(np.asarray(sh.items[j]["est"].centre[:2]) - np.asarray(est.centre[:2]))) >= PAR.D_ARM + 0.05 for j in earlier)

        early = not near and starts_apart()
        if not early:
            # (w3g) before its turn only with room where it lies (the box is then this hand's while it waits for nothing else)
            free_now = lambda kk: starts_apart() and ahead_free(kk) and PAR.room_for(ctx, arm, sh, pt)  # noqa: E731
            if not sh.my_turn(k) and not free_now(k):
                # (w3f) its turn has not come: this hand's relays to the middle (they need no box) go now instead of waiting
                for r in [r for r in getattr(sh, "relays", []) if r["arm"] == arm and r["k"] not in relays_done]:
                    if sh.abort or sh.my_turn(k) or (free_now and free_now(k)):
                        break
                    ctx.note("par: relay while waiting for its turn", arm, k)
                    yield from carry_relay(r)
                if sh.abort:
                    return "abort"
            if not sh.my_turn(k) and not free_now(k) and not PAR.parked(ctx, arm):
                sh.goal[arm] = None  # an empty hand waits for its turn out of the other hand's way
                yield from S.retreat(ctx, arm)
            yield from PAR.wait_turn(ctx, arm, sh, k, also=free_now)
            if sh.abort:
                return "abort"
            if near:
                yield from PAR.take_box_parked(ctx, arm, sh)
        yield from PAR.wait_room(ctx, arm, sh, pt, "grasp " + kind)
        sh.goal[arm] = pt

        def replan(e, used, it=it):
            cs = yield from _grasps(ctx, e, it["sp"]["kn"], it["front"], fronts.FRONT_RULES.get(it["sp"]["kind"]))
            p = yield from _plan_for(ctx, box, it["f"], e, it["sp"], cs, (arm,), used)
            return p

        ctx.note("par: take", arm, kind, "early" if early else "in turn", "near" if near else "")
        # (w2h) a thing beside the box: the hand comes down onto it from above the box's height
        high = (P.TZ + max(float(box.top_h), float(box.wall_h)) + HIGH_OVER) if near else None
        held, plan, why, slipped = yield from PAR.grasp_and_lift(ctx, it["plan"], est, sp["kn"], sh, relook=prompts, replan=replan, high=high)
        if held:
            sh.held.add(k)
        if plan is not None and it["front"] is not None:  # where along the thing the fingers closed (towards its front, share of its length)
            gd = np.asarray(plan.g.pos[:2], dtype=np.float64) - np.asarray(est.centre[:2], dtype=np.float64)
            ctx.note("pack_rl_grasp", round(float(gd[0] * math.cos(it["front"]) + gd[1] * math.sin(it["front"])) / max(float(est.size[0]), 1e-6), 3),
                     round(float(est.size[0]), 3), round(float(plan.g.zt), 4), kind, str(why))
        cache = ctx.mem.setdefault("measured", [])
        cache[:] = [c for c in cache if float(np.linalg.norm(c["xy"] - f.xy[:2])) >= 0.04]  # taken (or tried): no longer where measured
        back = False
        done_n = 0  # waypoints of the carry already gone through (the part that does not need the box)
        if held and not sh.abort:
            n_free = PAR.free_part(plan, box)
            if n_free:
                last = plan.way[n_free][1]
                yield from PAR.wait_room(ctx, arm, sh, np.asarray(last, dtype=np.float64), "carry, first part", holding=True)
                sh.goal[arm] = np.asarray(last, dtype=np.float64)
                ctx.note("par: carry first part", arm, kind, [w[0] for w in plan.way[1:1 + n_free]])
                why1 = yield from PAR.carry_part(ctx, plan, slipped, sp["kn"], 1, 1 + n_free)
                if why1:
                    held, why = False, why1
                    ctx.note("place:", why1, round(float(ctx.grip[arm]), 3))
                    yield from PAR.open_up(ctx, arm)
                else:
                    done_n = n_free
        if held:
            if sh.lock != arm:
                yield from PAR.wait_turn(ctx, arm, sh, k, also=ahead_free)
            moved = False
            if not sh.abort:
                yield from PAR.take_box(ctx, arm, sh)
                fp = PAR.front_point(box)
                yield from PAR.wait_room(ctx, arm, sh, fp, "box", holding=True)
                sh.goal[arm] = fp
                # [src:hand-set] wait up to 20 steps for the other hand to clear the view (dev: half of these checks were skipped)
                moved = yield from _box_check(ctx, box, prompts_box, remeasure=False, wait_hidden=20, arm=arm)
            if sh.abort or moved == "far":
                sh.abort = True
                back = True
            else:
                sp2 = _spec(ctx, box, want, f, est, it["front"], sp["finfo"])
                if sp["slot"].get("lane"):
                    sp2 = _with_lane(box, sp2, sp["slot"]["t"])
                if sp["slot"]["s"] != 0:
                    slots = [sp2["slot"]] + sp2["alts"]
                    chosen = min(slots, key=lambda sl: math.hypot(sl["s"] - sp["slot"]["s"], sl["t"] - sp["slot"]["t"]))
                    sp2 = dict(sp2, slot=chosen, alts=[sl for sl in slots if sl is not chosen])
                # [src:hand-set] the same box and place: within 4 mm and about 1 deg (0.02 rad), the measurement's own repeatability
                same = (not moved and all(abs(a - b) < 0.004 for a, b in zip(sp2["box"][:2], sp["box"][:2])) and abs(P.wrap(sp2["box"][2] - sp["box"][2])) < 0.02
                        and all(abs(sp2["slot"][x] - sp["slot"][x]) < 0.004 for x in ("s", "t", "tip", "land")))
                if not same:
                    nn = plan.info.get("way") != "near"
                    p2 = yield from _plan_for(ctx, box, f, est, sp2, [], (arm,), fixed=plan, no_near=nn)
                    for sl in ([] if p2 is not None else sp2["alts"]):  # this grasp may still reach another place across the box
                        p2 = yield from _plan_for(ctx, box, f, est, dict(sp2, slot=sl), [], (arm,), fixed=plan, no_near=nn)
                        if p2 is not None:
                            sp2 = dict(sp2, slot=sl)
                            break
                    ctx.note("par: carry planned again", kind, "box moved" if moved else "box or contents", p2 is not None)
                    if p2 is not None:
                        plan, sp = p2, sp2
                        done_n = 0  # the new way from where the hand is now
                        n2 = PAR.free_part(plan, box)
                        if n2:  # the hand already holds the thing turned as the new way wants it there: on from the front of the box
                            _, Rh = ctx.arms.fk(arm, ctx.q[arm])
                            Rw = plan.way[n2][2]
                            dR = Rh.numpy().astype(np.float64).T @ (Rw.numpy().astype(np.float64) if hasattr(Rw, "numpy") else np.asarray(Rw))
                            if math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1.0) / 2.0)))) < 6.0:  # [src:hand-set] same hand rotation
                                done_n = n2
                    else:  # this grasp cannot put it where it goes now: back down where it was, for the one-after-the-other way
                        back = True
        if back:
            yield from PAR.put_back(ctx, plan)
            sh.put_back.append(k)
            res[k] = "put back"
            sh.finished.add(k)
            sh.held.discard(k)
            PAR.free_box(sh, arm)
            sh.goal[arm] = None
            ctx.note("pack", kind, "put back", "par", arm)
            return None
        if held:
            why = yield from PAR.carry_rest(ctx, plan, slipped, sp["kn"], start=1 + done_n)
            if why is not None:  # it left the hand on the way: open, up (as pick_place does)
                ctx.note("place:", why, round(float(ctx.grip[arm]), 3))
                yield from PAR.open_up(ctx, arm)
            if why is None:
                yield from PAR.away_line(ctx, arm, box, sp["kn"])
                foot = _footprint(sp)
                box.contents.append(foot)
                why = yield from CHECK.certify_release(ctx, box, kind, it["est"], it["front"], foot, want, done, sp["finfo"])
                if ctx.shell.hook:
                    ctx.shell.hook("pose", ctx, {"c": np.array(box.env(sp["slot"]["s"], sp["slot"]["t"]))})
        res[k] = str(why)
        if why not in ("placed", "release pending", "release observed"):
            ctx.mem.setdefault("pack_failed", []).append((float(f.xy[0]), float(f.xy[1])))
        sh.finished.add(k)
        sh.held.discard(k)
        PAR.free_box(sh, arm)
        sh.goal[arm] = None
        sh.walls = PAR.walls_now(box)
        ctx.note("pack", kind, str(why), "par", arm)
        return None

    relays_done = set()

    def carry_relay(r):
        """One thing this hand puts down in the middle for the other hand (no box needed)."""
        relays_done.add(r["k"])
        k, f, est, sp = r["k"], r["f"], r["est"], r["sp"]
        kind = sp["kind"]
        pt = np.r_[est.centre[:2], P.TZ + 0.12]
        yield from PAR.wait_room(ctx, arm, sh, pt, "relay take " + kind)
        sh.goal[arm] = pt
        ctx.note("par: relay", arm, kind, np.round(r["spot"], 3).tolist())

        def rreplan(e, used, r=r):
            cs = yield from _grasps(ctx, e, r["sp"]["kn"], r["front"], fronts.FRONT_RULES.get(r["sp"]["kind"]))
            _, oth = _walls_and_others(ctx, box, r["f"].mask)
            # A fresh grasp can send the cargo along a different path. Check the replan against the latest box.
            for sweep in ((True, False) if r.get("sweep") else (False,)):
                p = yield from ctx.call(P.plan_pick_place, ctx.arms, e, cs, ctx.q.clone(), (arm,), tuple(used), r["sp"]["dyaw"], box, {"xy": r["spot"]},
                                        r["sp"]["transit"], 0.003, 0.0, None if r.get("nowalls") else PAR.walls_now(box), oth, kn=r["sp"]["kn"], stage_sweep=sweep, pool="cpu")
                if p is not None:
                    break
            return p

        prompts = [kind] if kind not in fronts.GENERIC else [kind, "object"]
        held, plan, why, slipped = yield from PAR.grasp_and_lift(ctx, r["plan"], est, sp["kn"], sh, relook=prompts, replan=rreplan)
        cache = ctx.mem.setdefault("measured", [])
        cache[:] = [c for c in cache if float(np.linalg.norm(c["xy"] - f.xy[:2])) >= 0.04]
        if held:
            sp_pt = np.r_[r["spot"], P.TZ + 0.12]
            yield from PAR.wait_room(ctx, arm, sh, sp_pt, "relay spot", holding=True)
            sh.goal[arm] = sp_pt
            ctx.note("stage route in hand", kind, arm, bool(plan.info.get("table_end_verified")), plan.info.get("stage_clearance_mm"))
            why = yield from PAR.carry_rest(ctx, plan, slipped, sp["kn"])
            if why is not None:
                ctx.note("place:", why, round(float(ctx.grip[arm]), 3))
                yield from PAR.open_up(ctx, arm)
            else:
                why = "table release"
        res[k] = why if why == "table release" else "relay " + str(why)
        if why != "table release":
            ctx.mem.setdefault("pack_failed", []).append((float(f.xy[0]), float(f.xy[1])))
        sh.goal[arm] = None
        ctx.note("pack", kind, res[k], "par", arm)
        yield from S.retreat(ctx, arm)  # out of the middle: the other hand may come there

    for it in mine:
        if sh.abort:
            break
        if (yield from one(it)) == "abort":
            break
    for r in [r for r in getattr(sh, "relays", []) if r["arm"] == arm and r["k"] not in relays_done]:
        if sh.abort:
            break
        yield from carry_relay(r)
    # (p_pack) relayed things this hand is to put in: each as soon as it lies in the middle (what it cannot find or plan again is left
    # for the second pass)
    for r in [r for r in getattr(sh, "relays", []) if r.get("recv") == arm]:
        if sh.abort:
            break
        if r["k"] not in res:  # not put down yet: wait out of the other hand's way
            if not PAR.parked(ctx, arm):
                sh.goal[arm] = None
                yield from S.retreat(ctx, arm)
            n = 0
            sh.waiting[arm] = True
            while r["k"] not in res and not sh.abort:
                n += 1
                yield
            sh.waiting[arm] = False
            if n:
                ctx.note("par: relay wait", arm, n, "steps")
        if sh.abort or res.get(r["k"]) != "table release":
            continue
        it = yield from _relay_take(ctx, arm, sh, box, want, r)
        if it is None:
            continue
        sh.order.append(it["k"])
        sh.items[it["k"]] = it
        if (yield from one(it)) == "abort":
            break
    sh.done[arm] = True
    if not PAR.parked(ctx, arm):
        yield from S.retreat(ctx, arm)


def _relay_pose(cam, mask, thing):
    """Fit the previously measured rigid shape to its current head silhouette after the other hand released it."""
    original = thing["est"]
    z = original.table_z + 0.5 * original.height  # [src:measured] middle of the observed hull
    obs = cam.mask_points_on_plane(mask, z)
    if not len(obs) or not np.isfinite(obs).all():
        return None
    observed_xy = obs[:, :2].mean(0)
    best = None
    # [src:hand-set] search either side of the commanded heading; a poor silhouette match falls back to wrist views.
    for correction in np.deg2rad((-30, -20, -10, 0, 10, 20, 30)):
        turn = thing["sp"]["dyaw"] + correction
        est = _moved_est(original, observed_xy, turn)
        # [src:hand-set] one pixel closes holes between projected voxels at head-camera resolution
        pred = cam.silhouette(est.points, dilate=1)
        xy = cam.mask_points_on_plane(pred, z)
        if not len(xy) or not np.isfinite(xy).all():
            continue
        centre = observed_xy + (observed_xy - xy[:, :2].mean(0))
        est = _moved_est(original, centre, turn)
        pred = cam.silhouette(est.points, dilate=1)
        overlap = np.count_nonzero(mask & pred) / max(1, np.count_nonzero(mask | pred))
        if best is None or overlap > best[0]:
            best = overlap, est, turn
    if best is None or best[0] < 0.70:  # [src:hand-set] require strong agreement before reusing the measured grasp geometry
        return None
    overlap, est, turn = best
    front = P.wrap(thing["front"] + turn) if thing["front"] is not None else None
    return est, front, dict(thing.get("finfo") or thing["sp"].get("finfo") or {}, by="relay silhouette", overlap=round(overlap, 3))


def _table_neighbours(found, kind, spot):
    # [src:hand-set] The same 8 cm region the receiver searches around a hand-off on the table.
    return [g for g in found if g.prompt == kind and float(np.linalg.norm(g.xy[:2] - spot)) < 0.08]


def _table_witness(ctx, box, kind, spot, arm):
    """Reacquire one named object at the hand-off, or locate it on clear table from two cameras."""
    prompts = [kind]
    for fresh in (False, True):
        if fresh:
            if not PAR.parked(ctx, arm):
                yield from S.retreat(ctx, arm)
            yield from ctx.steps(2)  # [src:hand-set] independent image after the hand clears
        found = yield from S.see(ctx, prompts, threshold=0.3, max_area=40000)  # [src:hand-set] ordinary table recognition
        near = _table_neighbours(found, kind, spot)
        if len(near) == 1 and kind not in fronts.GENERIC:
            return near[0], "near"
    named = [g for g in found if g.prompt == kind and g.prompt not in fronts.GENERIC]
    if len(named) == 1:
        g = named[0]
        es = yield from S.estimate_all(ctx, [g], prompts=[kind], use_wrists=True)
        if es and es[0].ok and len(es[0].views) >= 2:
            est = es[0]
            frame = np.abs(box.frame(est.centre))
            # [src:measured] exclude the box and its flaps using the object's measured footprint.
            reach = 0.5 * math.hypot(*est.size)
            if np.any(frame > np.asarray([box.length, box.width]) / 2 + reach):
                g.xy = np.r_[est.centre, g.xy[2]]
                return g, "found away"
    return None, "unseen"


def _relay_take(ctx, arm, sh, box, want, r):
    """(p_pack) A relayed thing as it now lies in the middle, for the hand that is to put it in (inside ctx.parallel: only this hand
    looks; the head camera finds it again near its spot). -> an item for _hand's `one` (as _preplan's), or None: not seen again, no
    estimate or no plan (it is left for the second pass)."""
    kind = r["sp"]["kind"]
    prompts = [kind] if kind not in fronts.GENERIC else [kind, "object"]
    pt = np.r_[r["spot"], P.TZ + 0.12]
    yield from PAR.wait_room(ctx, arm, sh, pt, "relay look " + kind)
    g, where = yield from _table_witness(ctx, box, kind, r["spot"], arm)
    ctx.note("relay: witness", kind, where, np.round(r["spot"], 3).tolist(),
             None if g is None else np.round(g.xy[:2], 3).tolist())
    if g is None:
        ctx.note("par: relayed thing not seen again", kind)
        return None
    r["observed"] = True
    r["spot"] = np.array(g.xy[:2])
    pt = np.r_[r["spot"], P.TZ + 0.12]  # [src:hand-set] the receiver's table approach height
    g.info["kind"] = kind
    yield from PAR.wait_room(ctx, arm, sh, pt, "observed relay " + kind)
    sh.goal[arm] = pt
    fitted = (yield from ctx.call(_relay_pose, ctx.head, g.mask, r, pool="cpu")) if where == "near" else None
    if fitted is None:
        est, front, finfo = yield from _measure_front(ctx, g, arm=arm)
    else:
        est, front, finfo = fitted
        ctx.note("relay silhouette", kind, finfo["overlap"])
    if est is None:
        sh.goal[arm] = None
        return None
    # the scene was taken with the thing where it first lay: that is no obstacle any more
    g2 = dataclasses.replace(g, mask=g.mask | r["f"].mask)
    sp = _spec(ctx, box, want, g2, est, front, finfo)
    cs = yield from _grasps(ctx, est, sp["kn"], front, fronts.FRONT_RULES.get(kind))
    plan = yield from _plan_for(ctx, box, g2, est, sp, cs, (arm,), [], no_near=True)
    if plan is None and fitted is not None:
        est, front, finfo = yield from _measure_front(ctx, g, arm=arm)
        if est is not None:
            sp = _spec(ctx, box, want, g2, est, front, finfo)
            cs = yield from _grasps(ctx, est, sp["kn"], front, fronts.FRONT_RULES.get(kind))
            plan = yield from _plan_for(ctx, box, g2, est, sp, cs, (arm,), [], no_near=True)
    if plan is None:
        ctx.note("par: relayed thing, no plan", kind)
        sh.goal[arm] = None
        return None
    ctx.note("par: relay take", arm, kind, plan.info.get("way"))
    return {"k": r["k"], "f": g2, "est": est, "front": front, "sp": sp, "plan": plan, "arm": arm, "cands": cs}


def _round_par(ctx, box, want, container, prompts_box, done, hints=None, second=False):
    """The round with both hands: the things outside the box are seen and ordered as in _round; both hands measure the things on their
    own side at the same time; every thing is planned (as if the ones before had gone where planned) and goes to the hand of its plan;
    the hands work in parallel (_hand). What no single hand can take and put in (a relay via the middle) and what was not measured
    goes through _round's one-after-the-other way afterwards. -> how many were put in.
    hints: [(spot, heading, kind)] of things the hands put down in the middle in a first pass (second=True: this is the second pass
    over what is left, both hands again; no more relays in it, what it leaves goes the one-after-the-other way)."""
    yield from S.observe_pose(ctx)
    things = yield from _things(ctx, box, container)
    CHECK.sighting(ctx, things)
    yield from S.scene(ctx)
    _scene_box(ctx, box)
    for spot, heading, kind in (hints or []):  # put down in the first pass with its front this way
        near = _table_neighbours(things, kind, spot)
        if len(near) == 1:
            g = min(near, key=lambda g: float(np.linalg.norm(g.xy[:2] - spot)))
            g.info["kind"] = kind or g.info.get("kind")
            g.info["front_hint"] = heading
    things = yield from _order(ctx, things)
    tobs = [{"kind": f.info.get("kind"), "xy": np.round(f.xy[:2], 4).tolist(), "st": np.round(box.frame(np.asarray(f.xy[:2], dtype=np.float64)), 4).tolist()} for f in things]
    perm = RL.order(ctx, [dict(o, box_xy=np.round(box.centre, 4).tolist(), box_yaw=round(float(box.yaw), 4)) for o in tobs])
    things = [things[k] for k in perm]
    ctx.note("things", [(f.info.get("kind"), round(f.score, 2), np.round(f.xy[:2], 3).tolist()) for f in things])
    ctx.mem.setdefault("pack_places", []).extend([np.asarray(f.xy[:2], dtype=float) for f in things])
    if not things:
        return 0
    # 1. the looks: each hand the things on its own side, both at once
    side = {0: [], 1: []}
    for k, f in enumerate(things):
        side[1 if float(f.xy[0]) > 0 else 0].append(k)
    for a in (0, 1):  # one hand would look at two more than the other: the one nearest the middle goes to the other hand
        if len(side[a]) - len(side[1 - a]) >= 2:
            k = min(side[a], key=lambda k: abs(float(things[k].xy[0])))
            side[a].remove(k)
            side[1 - a].append(k)
    # Re-observe a failed grasp from a different wrist when that wrist has a feasible view.
    # The old measurements stay out of the cache for this attempt.
    failures = ctx.mem.get("pack_failed", []) + ctx.mem.get("pack_no_est", [])
    retry = {k for k,f in enumerate(things) if any(np.linalg.norm(f.xy[:2] - xy) < SAME for xy in failures)}
    for k in retry:
        f = things[k]
        cache = ctx.mem.setdefault("measured", [])
        cache[:] = [c for c in cache if np.linalg.norm(c["xy"] - f.xy[:2]) >= SAME]
    if retry:
        original_side = {k:a for a, ks in side.items() for k in ks}
        for k in sorted(retry):
            a = original_side[k]
            side[a].remove(k)
            side[1 - a].append(k)
    sh0 = PAR.Shared(box, [])
    M = {}
    todo = {a: [np.r_[things[k].xy[:2], P.TZ + 0.12] for k in side[a]] for a in (0, 1)}

    def looks(a):
        for j, k in enumerate(side[a]):
            f = things[k]
            pt = todo[a][0]
            if j and not PAR.parked(ctx, a):
                # from the last look's low pose straight to the next thing's look swept the hand through the box or a thing more often
                # than from up and back (dev seed 304: a look motion pushed the box > 25 mm in 11 of 40 episodes, V7R 6 of 80): up and
                # back first, as the one-after-the-other round does
                yield from S.retreat(ctx, a)
            yield from PAR.wait_room(ctx, a, sh0, pt, "look")
            sh0.goal[a] = pt
            M[k] = yield from _measure_front_r(ctx, f, arm=a)
            sh0.goal[a] = None
            todo[a].pop(0)
        # done: out of the way if the other hand still has a look to take near here
        # [src:hand-set] D_ARM and 10 cm: the other hand's next look pose comes down from above this hand's
        if any(float(np.linalg.norm(PAR.hand_pt(ctx, a) - q)) < PAR.D_ARM + 0.1 for q in todo[1 - a]) and not PAR.parked(ctx, a):
            yield from S.retreat(ctx, a)
        return None

    yield from ctx.parallel(looks(0), looks(1))
    ok = [k for k in range(len(things)) if M.get(k) and M[k][0] is not None]
    lost = [k for k in range(len(things)) if k not in ok]
    # 2. plan them all, the hands in turn where the order allows, and plan again in that order
    yield from _box_check(ctx, box, prompts_box)
    ok, lanes = _floor_layout(box, M, ok)
    ctx.note("floor lanes", [(things[k].info.get("kind"), round(t, 3)) for k,t in lanes.items()])
    items, none = yield from _preplan(ctx, box, want, things, M, ok, lanes)
    alt = _alternate(items)
    alt = [it for it in alt if it["k"] in lanes] + [it for it in alt if it["k"] not in lanes]
    if [it["k"] for it in alt] != [it["k"] for it in items]:
        items2, none2 = yield from _preplan(ctx, box, want, things, M, [it["k"] for it in alt], lanes)
        if len(items2) >= len(items):
            items, none = items2, none + none2  # alternate only replanned the direct items; keep the deferred transfers
    relays, none = ([], none) if second else (yield from _relay_plans(ctx, box, want, things, M, none))
    ctx.note("par: plan", [(things[it["k"]].info.get("kind"), it["arm"], it["plan"].info.get("way")) for it in items], "no plan", [things[k].info.get("kind") for k in none],
             "relays", [(things[r["k"]].info.get("kind"), r["arm"], np.round(r["spot"], 3).tolist()) for r in relays])
    # 3. both hands
    sh = PAR.Shared(box, [it["k"] for it in items])
    sh.items = {it["k"]: it for it in items}
    sh.relays = relays
    sh.walls = PAR.walls_now(box)
    res = {}
    n0 = ctx.mem.get("pack_release_count", 0)
    yield from ctx.parallel(_hand(ctx, 0, sh, box, want, prompts_box, done, res), _hand(ctx, 1, sh, box, want, prompts_box, done, res))
    n = ctx.mem.get("pack_release_count", 0) - n0
    # 4. what one hand cannot both take and put in (relays), what failed to be measured, what was put back and what was not taken
    # because the box was pushed far: one after the other, as _round (it measures the box again when it has moved far). The things put
    # down in the middle for the other hand are found again near their spots, with the heading they were put down with.
    relay_ks = {r["k"] for r in relays}
    # (a relayed thing that the other hand took and put back lies at its relay spot: found again there, as one never taken)
    left = [it["k"] for it in items if it["k"] not in res] + [k for k in sh.put_back if k not in relay_ks] + [r["k"] for r in relays if r["k"] not in res]
    rest = [things[k] for k in none + lost + left]
    placed_mid = [r for r in relays if res.get(r["k"]) == "table release" or r["k"] in sh.put_back]
    if placed_mid and not sh.abort:
        # (p_pack) what was put down in the middle (and whatever else is still outside the box): a second pass with both hands
        hints = [(r["spot"], None, things[r["k"]].info.get("kind")) for r in placed_mid if r.get("observed")]
        ctx.note("par: second pass", [h[2] for h in hints])
        n += yield from _round_par(ctx, box, want, container, prompts_box, done, hints=hints, second=True)
        return n
    if placed_mid:
        yield from S.observe_pose(ctx)
        again = yield from _things(ctx, box, container)
        yield from S.scene(ctx)
        _scene_box(ctx, box)
        for r in placed_mid:
            near = _table_neighbours(again, things[r["k"]].info.get("kind"), r["spot"])
            if len(near) == 1:
                g = min(near, key=lambda g: float(np.linalg.norm(g.xy[:2] - r["spot"])))
                g.info["kind"] = things[r["k"]].info.get("kind", g.info.get("kind"))
                g.info.pop("front_hint", None)
                rest.insert(0, g)
    if rest:
        n += yield from _queue(ctx, box, want, container, prompts_box, done, rest)
    return n


# (p_pack, w4c) a vehicle's front from its measured shape: the end away from its roof (the highest part of the measured hull sits over
# the cabin, behind the middle of most cars). On earlier development layouts (labels from the task outcome: a car put in the box
# with its axis right had its front right or wrong), the first looks of 162 cars: this rule right 151, the part votes + learned
# weighting 136 (a muscle car with racing stripes 13 / 17 against 1 / 17; a pickup 34 / 37 both).
ROOF_TOP = 0.85  # [src:hand-set] the roof: hull points within 15 % of the top height (99th percentile)


def _roof_share(est):
    """Where the top of the measured hull lies along the long axis (+u = est.yaw), as a share of the length from the middle; None
    when there are too few points."""
    pts = np.asarray(est.points, dtype=np.float64)
    if len(pts) < 20:
        return None
    eu, _ = P.axes(est.yaw)
    u = (pts[:, :2] - np.asarray(est.centre, dtype=np.float64)) @ eu
    h = pts[:, 2] - float(est.table_z)
    lo, hi = np.percentile(u, 2), np.percentile(u, 98)
    top = h >= ROOF_TOP * np.percentile(h, 99)
    if top.sum() < 3:
        return None
    return float((np.mean(u[top]) - 0.5 * (lo + hi)) / max(hi - lo, 1e-6))


def _measure_front_r(ctx, f, arm=None):
    """_measure_front, and for a vehicle whose front was not handed over (no relay hint) the end away from its roof."""
    est, front, finfo = yield from _measure_front(ctx, f, arm=arm)
    if est is None or not isinstance(finfo, dict) or finfo.get("rule") != "vehicle" or finfo.get("by") == "hint":
        return est, front, finfo
    r = _roof_share(est)
    if r is None or r == 0.0:
        return est, front, finfo
    front2 = P.wrap(float(est.yaw) + (math.pi if r > 0 else 0.0))
    finfo = dict(finfo, by="roof", by_before=finfo.get("by"), roof=round(r, 3), front_deg=round(math.degrees(front2), 1))
    ctx.note("front", f.info.get("kind", f.prompt), finfo)
    return est, front2, finfo


def _spread(spots, n=6, sep=0.08):
    """(p_pack) Up to n of the free spots (nearest first) at least sep apart.
    [src:hand-set] 6 spots, 8 cm: the 4 nearest grid spots lie within 5 cm of one another, and when the carry to one met the box walls
    the others did too (dev: 'no relay' with 14-26 free spots)."""
    out = []
    for s in spots:
        if all(float(np.linalg.norm(np.asarray(s) - np.asarray(q))) >= sep for q in out):
            out.append(s)
        if len(out) >= n:
            break
    return out


def _arm_order(est, box):
    """The hands in the order to try for a thing: the one on its side of the table first; (w3d) for a thing beside the box, the one on
    its side of the box (the other reaches across the box to it: dev frames seed 305, a right hand going for a thing lying against the
    left of a box on the right pushed an upright flap and the box 25 cm)."""
    if box is not None and PAR.near_box(box, est):
        return (0, 1) if float(est.centre[0]) < float(box.centre[0]) else (1, 0)
    return (1, 0) if est.centre[0] > 0 else (0, 1)


def _moved_est(est, xy, turn):
    """The estimate of the thing put down at xy, turned by `turn` about the vertical (the relay puts it down already turned)."""
    c = np.asarray(est.centre[:2], dtype=np.float64)
    co, si = math.cos(turn), math.sin(turn)
    Rm = np.array([[co, -si], [si, co]])
    pts = np.asarray(est.points, dtype=np.float64).copy()
    pts[:, :2] = (pts[:, :2] - c) @ Rm.T + np.asarray(xy, dtype=np.float64)
    yaw = (float(est.yaw) + turn + math.pi / 2) % math.pi - math.pi / 2
    return dataclasses.replace(est, points=pts, centre=(float(xy[0]), float(xy[1])), yaw=yaw, views=[], info=dict(est.info))


def _relay_plans(ctx, box, want, things, M, ks):
    """For each thing no hand can both take and put in: a free spot in the middle of the table (as _pack_one: clear of the box and
    of the other things, and of the spots taken before) and a plan to put it down there, already turned, by the hand that can take it.
    -> (relay items, things without a spot or a plan)."""
    out, rest, taken = [], [], []
    goal = _target_front(box, want)
    for k in ks:
        f = things[k]
        est, front, finfo = M[k]
        sp = _spec(ctx, box, want, f, est, front, finfo)
        _, others = _walls_and_others(ctx, box, f.mask)
        if taken:
            others = np.concatenate((others, np.array(taken))) if len(others) else np.array(taken)
        spots = P.free_spots(box, sp["L"], sp["W"], goal, others)
        cands = []
        if spots:
            cands = yield from _grasps(ctx, est, sp["kn"], front, fronts.FRONT_RULES.get(sp["kind"]))
        order = _arm_order(est, box)
        plan, spot, recv = None, None, None
        # (p_pack) the carry to the spot planned clear of the box walls first; if no spot has such a plan, again without that check, as
        # V7R's relays (dev smoke w1q: 7 relays without the check, none moved the box; with it, 3 of 4 things in a box-at-the-side
        # episode had no relay in the two-hand round) [src:common-sense]
        skipped = 0
        rejected = []
        for sweep, nowalls in ((True, False), (False, False), (False, True)):
            # First seek a clear route for both the arm and the payload. Then retain the original two fallback passes.
            for spot in _spread(spots):  # a free spot the hand cannot reach turned, or from which no hand can put it in: the next one
                diagnostics = {}
                plan = yield from ctx.call(P.plan_pick_place, ctx.arms, est, cands, ctx.q.clone(), order, (), sp["dyaw"], box, {"xy": spot}, sp["transit"],
                                           0.003, 0.0, None if nowalls else PAR.walls_now(box), others, kn=sp["kn"], stage_sweep=sweep, dbg=diagnostics, pool="cpu")
                if plan is None:
                    if sweep:
                        skipped += 1
                        if diagnostics.get("sweeps"):
                            rejected.append(diagnostics["sweeps"][0])
                    continue
                # (p_pack) only a spot from which a hand can then put it in: the thing as it would lie there, turned, planned into the box
                e2 = _moved_est(est, spot, sp["dyaw"])
                sp2 = _spec(ctx, box, want, f, e2, goal, finfo)
                cs2 = yield from _grasps(ctx, e2, sp2["kn"], goal, fronts.FRONT_RULES.get(sp2["kind"]))
                ok2 = None
                for a2 in (1 - plan.arm, plan.arm):  # (the other hand first: it is the one free to take it then)
                    ok2 = yield from _plan_for(ctx, box, f, e2, sp2, cs2, (a2,), no_near=True)
                    if ok2 is not None:
                        recv = a2
                        break
                if ok2 is None:
                    ctx.note("par: relay spot gives no way into the box", f.info.get("kind"), np.round(spot, 3).tolist())
                    plan = None
                    continue
                break
            if plan is not None:
                ctx.note("stage swept plan", f.info.get("kind"), bool(sweep), skipped, rejected, plan.info.get("stage_options_checked"), plan.info.get("stage_clearance_mm"), bool(plan.info.get("table_end_verified")))
                if nowalls:
                    ctx.note("par: relay, box walls not checked on the carry", f.info.get("kind"), np.round(spot, 3).tolist())
                break
        if plan is None:
            ctx.note("par: no relay", f.info.get("kind"), len(spots), "free spots")
            rest.append(k)
            continue
        out.append({"k": k, "f": f, "est": est, "front": front, "sp": sp, "plan": plan, "arm": plan.arm, "spot": np.asarray(spot, dtype=float), "goal": goal,
                    "recv": recv, "nowalls": nowalls, "sweep": sweep})
        eu, ev = P.axes(goal)  # its footprint there, as points (the next spot keeps clear of it)
        taken += [[*(spot + a * 0.5 * sp["L"] * eu + b * 0.5 * sp["W"] * ev), P.TZ + 0.01] for a in (-1, -0.5, 0, 0.5, 1) for b in (-1, 0, 1)]
    return out, rest


def _audit_bad(ctx, box, want):
    """(o_pack) Nothing is left outside the box: the hands home, then the box audit (AUD.audit). -> the first thing to lay again that
    has not been laid again too often (AUD.PER_KIND, AUD.TOTAL), or None."""
    fixes = ctx.mem.setdefault("audit_fixes", {})
    if sum(fixes.values()) >= AUD.TOTAL:
        return None
    if not S.at_home(ctx):
        yield from S.go_home(ctx)
    yield from ctx.steps(2)  # [src:hand-set] the arms settle at home before one of them leaves for the look
    kinds_est = {r["kind"]: r["est"] for r in ctx.mem.get("pack_receipts", []) if r["kind"] not in fronts.GENERIC and r.get("est") is not None}
    if not kinds_est:
        return None
    bad = yield from AUD.audit(ctx, box, want, kinds_est)
    bad = [b for b in (bad or []) if fixes.get(b[0], 0) < AUD.PER_KIND]
    return bad[0] if bad else None


@script(r"place all (?:of )?the objects into the (?P<container>[a-z]+) with their fronts?(?: sides?)? facing (?P<side>left|right)")
def pack_all(ctx, container, side):
    want = SIDES[side.lower()]
    prompts_box = [container]
    done = []
    ctx.mem["pack_done"] = done
    W = {"box": None}

    def first(ctx):
        """Find and measure the box, then one round over everything outside it. -> False if no box was found."""
        yield from S.observe_pose(ctx)
        box = yield from _find_box(ctx, prompts_box)
        if box is None:
            ctx.result["fail"] = "no box"
            return False
        ctx.result.pop("fail", None)
        W["box"] = ctx.mem["box"] = box
        n = yield from _round_par(ctx, box, want, container, prompts_box, done)
        ctx.result.update(release_attempts=ctx.mem.get("pack_release_count", 0), placed=len(done), done=done)
        return True

    def outside(ctx, box):
        """Keep visible objects pending even when an earlier grasp or measurement failed."""
        return (yield from _things(ctx, box, container))

    def check(ctx):
        """Done when the head camera sees nothing left outside the box. Looks from where the hands are when they leave the box and the
        places of the things free in its view; else from the observation pose."""
        box = W["box"]
        if box is None:
            return False, "box"
        es, et = P.axes(box.yaw)
        pts = [np.r_[box.centre + a * 0.5 * box.length * es + b * 0.5 * box.width * et, P.TZ + box.wall_h] for a in (-1, 1) for b in (-1, 1)]
        pts += [np.r_[np.asarray(xy, dtype=float), P.TZ + 0.02] for xy in ctx.mem.get("pack_places", [])]  # [src:hand-set] 2 cm up, as Found.xy
        if not S.head_sees(ctx, np.array(pts))[0]:
            yield from S.observe_pose(ctx)
        left = yield from outside(ctx, box)
        ctx.note("check: outside the box", [(f.info.get("kind"), np.round(f.xy[:2], 3).tolist()) for f in left])
        if left:
            return False, left
        bad = yield from _audit_bad(ctx, box, want)
        if bad is not None:
            return False, {"audit": bad}
        return (yield from CHECK.final_check(ctx, box, want))

    def repair(ctx, what):
        """No box yet: look for it again (and do the first round). Else another round over what is outside. -> False when there is no box to be found or nothing could be put in; then the hands go home first (the next look is
        from there)."""
        if what == "box":
            ok = yield from first(ctx)
        elif isinstance(what, dict) and "outside observation" in what:
            ok = bool((yield from _queue(ctx, W["box"], want, container, prompts_box, done, [what["outside observation"]])))
        elif isinstance(what, dict) and "foot" in what:
            ok = yield from FIX.repair(ctx, what, W["box"], want, container, prompts_box, done)
        elif isinstance(what, dict) and "audit" in what:
            fixes = ctx.mem.setdefault("audit_fixes", {})
            fixes[what["audit"][0]] = fixes.get(what["audit"][0], 0) + 1
            recs = ctx.mem.get("pack_receipts", [])
            kinds_est = {r["kind"]: r["est"] for r in recs if r.get("est") is not None}
            M = AUD.Bag(_moved_est=_moved_est, _spec=_spec, _grasps=_grasps, _arm_order=_arm_order, _away=_away, REL_UP=REL_UP)
            ok = yield from AUD.relay_again(ctx, what["audit"], W["box"], want, kinds_est, recs, M)
        else:
            k = yield from _round_par(ctx, W["box"], want, container, prompts_box, done)
            ctx.result["recovery_releases"] = ctx.result.get("recovery_releases", 0) + k
            ok = k > 0
        if not ok and not S.at_home(ctx):
            yield from S.go_home(ctx)
        return ok

    yield from first(ctx)
    yield from S.work_until_done(ctx, check, repair)
