"""Stacking for 'Stack the three bowls together.' (stack.py): build one stack out of things of a kind, where both arms reach.

Adapted from the library's stacking skill (rdskills/stacking.py of the stack_bowls V2R snapshot) for the 2026-11-17/18 rulings: no
step budget; no hard-coded size of the things: how much higher the next nested one sits (how far it sinks into the one below) and the
wall thickness the rim pinch assumed are placement corrections tuned by task outcome (NEST0, PINCH_WALL); the spot for a moved base
keeps clear of the things by their measured sizes; a hand counts as 'over the stack' within the measured rim radius plus a hand
margin; the end is the library's work_until_done with this module's own camera check (every bowl meant stands on the stack) and
repair (move the loose ones; after a failed round the stack is measured again with a low wrist look first, as in V2R).
(A head-camera measurement of the stack's top after each placement was tried on development layouts: it read 1.7 cm low, median of 25
placements with simulator truth as the label, worse than the nesting step below; it is not used.)

Open containers (nest=True: bowl, cup, ...) are nested: each is measured with a low and a top wrist look (rim circle, height), pinched
by its rim (one finger inside, one outside), carried over the stack and let go just above where it will sit.
Solid things (nest=False: block, box, ...) are put on top of each other: measured the same way (top face centre, height), grasped from
the perceived shape, lowered until their bottom is just above the stack's top, released.
If nothing stands in the middle of the table, the thing nearest the middle is moved there first and becomes the base.
Nothing here knows a task."""

import math
import os

import numpy as np
import torch

from .. import calib, grasp as G, objects as O, skills as S

TZ = calib.TABLE_Z
LEVEL = bool(int(os.environ.get("RDSK_STACK_LEVEL", "0")))  # measure the sag of a rim-pinched container and turn the hand back by it (no gain on held-out bowls: 6/10 with, 7/10 without)
# A pinched thing creeps in the fingers at every control step (the gripper's force ramps up from zero each step), so the time something
# is held counts more than how gently it is moved. Nested things (pinched by the rim, far from their centre of mass) sag fastest.
V_LIFT = float(os.environ.get("RDSK_STACK_VLIFT", "0.006"))  # nested things: lift after the pinch, m per control step
V_CARRY = float(os.environ.get("RDSK_STACK_VCARRY", "0.012"))  # nested things: carry, m per control step
# nested things are let go this far (m) above where they should rest (0 = lowered until they touch instead). Lowered to contact, the
# finger outside the wall reaches the rim of the one below and tips or drags the stack (held-out bowls: 5-7/10 lowered, 8/10 let go 3 cm above)
DROP = float(os.environ.get("RDSK_STACK_DROP", "0.03"))
EARLY = bool(int(os.environ.get("RDSK_STACK_EARLY", "1")))  # nested things: take the stack's lock BEFORE the pick, so nothing waits in the hand
# Timing of a nested thing's move. SLOW is what build_stack always did. FAST (build_stack(fast=True)) is the quicker one: a rim-pinched
# bowl was in the hand for 83 steps (median) with SLOW, sagging all the while, and a clean episode was long.
#   clear: how far the carried thing's bottom passes above the stack's top. A bowl pinched by its rim hangs with its far side low
#          (8-37 deg): at 6.5 cm that side caught the stack's rim on the way in and the bowl stood up on it instead of going in.
#   handoff: the hand that waits for the stack starts its grasp as soon as the other hand is over the stack (that hand lets go and
#          leaves while this one grasps), not only after the other hand has left.
SLOW = dict(v_lift=V_LIFT, v_carry=V_CARRY, lim=0.035, v_down=0.008, clear=0.065, handoff=False, open_after=True)
FAST = dict(v_lift=float(os.environ.get("RDSK_STACK_F_VLIFT", "0.010")), v_carry=float(os.environ.get("RDSK_STACK_F_VCARRY", "0.018")),
            lim=float(os.environ.get("RDSK_STACK_F_LIM", "0.05")), v_down=float(os.environ.get("RDSK_STACK_F_VDOWN", "0.012")),
            clear=float(os.environ.get("RDSK_STACK_F_CLEAR", "0.10")), handoff=bool(int(os.environ.get("RDSK_STACK_F_HANDOFF", "1"))),
            open_after=False)
FORCE = {k: os.environ.get("RDSK_STACK_" + k.upper()) for k in ("fast", "bind")}  # development A/B: overrides what the script asks for

# [src:rl] the nesting step: the next one is booked and let go as resting NEST0 above the bottom of the one below (released DROP above
# that). A placement correction, not a size. Dose curve (fix_o5, 11-18, development seed 170, 30 whole episodes per value, wall 8 mm):
# 1 / 2 / 3 cm -> 22 / 26 / 25 successes: 2 cm, in the plateau of 2-3 cm (the combination frozen, 2 cm with a 12 mm wall, ran the same
# 30 episodes: 28, as V2R).
NEST0 = float(os.environ.get("RDSK_SB_NEST0", "0.02"))
# [src:rl] the rim pinch's opening / radial placement correction (the 'wall' rim_grasps takes): the pinch centre sits half of it inside
# the measured rim radius and the fingers open half of it + 2.2 cm either side. A placement correction tuned by task outcome, not a
# measured wall. Dose curve (fix_o5, 11-18, development seed 170, standard 0-19 + random 0-4 / 10-14, 30 whole episodes per value, NEST0
# 2 cm): 4 / 8 / 12 mm -> 24 / 26 / 28 successes (V2R 28 on the same layouts): 12 mm, the best value tried (larger ones not tried).
PINCH_WALL = float(os.environ.get("RDSK_SB_WALL", "0.012"))
HAND_MARGIN = 0.03  # [src:hand-set] a hand that places a rim-pinched thing is within its rim radius of the stack's axis; plus this margin
CLEAR_MARGIN = 0.03  # [src:hand-set] a moved base's spot keeps this much free space to each other thing (beyond both radii), as V2R did
MAX_FLARE_DEG = 45.0  # [src:common-sense] upper limit on a measured outward wall lean: no cup or bowl leans out further near its rim
GIVE_UP = 3  # [src:hand-set] a thing seen loose where it has already been taken this many times is left alone (V2R took each at most 3 times: 3 rounds)


def wall_flare(est, centre=None, depth=0.022, band=0.004, max_deg=MAX_FLARE_DEG):
    """objects.wall_flare with a generic upper limit (was 28 deg, no source). How much an open container's outer wall leans outwards
    near the rim (rad; 0 = vertical wall), from the hull: its half width across the lowest side view's line of sight at the rim and
    `depth` below it. 0 when the estimate has no side view."""
    from ..hull import view_elevation

    side = [v for v in getattr(est, "views", [])[1:] if view_elevation(v.cam) <= 50.0]
    if not side or not est.ok:
        return 0.0
    v = min(side, key=lambda w: view_elevation(w.cam))
    d = np.asarray(v.cam.view_dir, dtype=np.float64)[:2]
    if np.linalg.norm(d) < 1e-6:
        return 0.0
    d /= np.linalg.norm(d)
    across = np.array([-d[1], d[0]])
    c = np.asarray(est.centre if centre is None else centre, dtype=np.float64)
    x = (est.points[:, :2] - c) @ across
    h = est.points[:, 2] - est.table_z

    def half_width(z):
        m = np.abs(h - z) <= band
        return 0.5 * float(np.percentile(x[m], 99) - np.percentile(x[m], 1)) if m.sum() >= 12 else None

    top = est.height - band - 0.5 * est.res
    w1, w0 = half_width(top), half_width(max(top - depth, 2 * band))
    if w1 is None or w0 is None:
        return 0.0
    dz = top - max(top - depth, 2 * band)
    return float(np.clip(math.atan2(w1 - w0, dz), 0.0, math.radians(max_deg))) if dz > 0.006 else 0.0


def rim_grasps(est, depth=0.018, n_ang=12, wall=None, lean_deg=(45.0, 30.0, 55.0, 20.0)):
    """grasp.rim_grasps with the pinch's opening / placement correction PINCH_WALL (tuned by outcome) and the generic flare limit.
    Pinch grasps on the wall of an open, round container: one finger inside, one outside, the closing axis along the wall's normal,
    the hand leaning along the rim tangent (humans grasp bowls this way: the official demos). `depth` = TCP below the rim along the
    wall (V1 development tuning). -> [Grasp] ordered around the rim starting from the robot's side (-y)."""
    wall = PINCH_WALL if wall is None else wall
    c, r = O.rim_circle(est)
    if r < 0.02:
        return []
    f = wall_flare(est, c)
    out = []
    step = 2 * math.pi / n_ang
    offs = [0] + [sgn * j for j in range(1, n_ang // 2 + 1) for sgn in (1, -1)][: n_ang - 1]
    tilts = tuple(math.radians(v) for v in lean_deg) + tuple(-math.radians(v) for v in lean_deg)
    for off in offs:
        psi = -math.pi / 2 + off * step
        rad = np.array([math.cos(psi), math.sin(psi)])
        rr = r - 0.5 * wall - depth * math.sin(f)  # down the wall from the rim: inwards by its lean
        p = np.array([c[0] + rr * rad[0], c[1] + rr * rad[1], est.top - depth * math.cos(f)])
        g = G.Grasp(p, psi, 0.5 * wall + 0.022, wall, 0.01 * abs(off), est.top - depth - est.table_z - G.TIP, False, "rim", tilts,
                    tilt_pref=math.radians(lean_deg[0]), roll=f)
        g.info.update(rim_centre=c.tolist(), rim_radius=r, flare_deg=round(math.degrees(f), 1))
        out.append(g)
    return out


def _site(items, own_r):
    """A free spot in the middle of the table for the stack: clear of every item (Found with .r = its measured radius) by both radii
    + CLEAR_MARGIN. own_r: the measured radius of the thing that will stand there."""
    for y in (-0.13, -0.08, -0.18, -0.03):  # [src:calib] spots both arms reach straight down to (reach map of the two arms)
        for x in (0.0, 0.06, -0.06, 0.12, -0.12):
            if all(np.hypot(f.xy[0] - x, f.xy[1] - y) > own_r + f.r + CLEAR_MARGIN for f in items):
                return np.array([x, y])
    return None


def on_stack(head, mask, xy, top, tol):
    """Is the thing of this head mask on the stack at `xy` (top `top` m above the table)? Its mask centre's viewing ray must pass within
    `tol` of the stack's vertical axis somewhere between the table and just above the top. (Where the ray meets the table is 4-5 cm
    farther from the camera for a thing that sits high: comparing that point with the stack's position called the stack's own top
    member 'loose', and it was taken off again; reported by acct2-stack_blocks.)"""
    for z in np.linspace(TZ, TZ + top + 0.03, 6):
        p = np.nanmedian(head.mask_points_on_plane(mask, float(z)), 0)[:2]
        if np.hypot(p[0] - xy[0], p[1] - xy[1]) < tol:
            return True
    return False


def _measure(ctx, f, prompts, nest, arm=None, radii=None):
    """-> (Estimate, reference point xy (rim centre / top face centre), grasp candidates or None for the default search)."""
    est = yield from S.inspect(ctx, f, prompts, looks=("low", "top"), arm=arm, only_arm=arm is not None)  # the top look: rim / top face centre to ~1 mm
    if est is None or not est.ok:
        return None
    if nest:
        rc, r = O.rim_circle(est)
        est.info["rim_r"] = float(r)
        if radii is not None:
            radii.append(float(r))
        return est, rc, rim_grasps(est)
    return est, np.array(est.centre), None


def _move(ctx, f, prompts, nest, target, heights, release_cmd, arm=None, station=None, tm=None, got=None, radii=None):
    """Measure one thing (or take `got`, its measurement), grasp it, carry it so that its reference point is over `target`, let go.
    heights() -> (carry_bottom, drop_bottom, floor or None): asked again just before the carry (the stack may have grown meanwhile);
    with a floor the thing is lowered from drop_bottom until it touches (at most to the floor) before the hand lets go.
    arm: the only arm to use (inside ctx.parallel); station: a lock to hold from before the carry until the hand has left.
    tm: timing of a nested thing's move (SLOW or FAST). radii: the measured rim radii so far (shared, for 'the other hand is over the stack').
    -> Estimate or None."""
    tm = SLOW if tm is None else tm
    if got is None:
        got = yield from _measure(ctx, f, prompts, nest, arm, radii)
    if got is None:
        return None
    est, ref, cands = got
    carry, drop, floor = heights()
    early = nest and EARLY and station is not None and arm is not None
    handoff = early and tm["handoff"]
    if handoff:
        # wait with an empty hand until the stack is free, or until the hand that has it has been over it for a few steps: it then
        # needs about as long to let go and leave as this hand needs to grasp and lift. A hand that places a rim-pinched thing is
        # within its rim radius of the stack's axis: the largest rim radius measured so far plus a hand margin.
        over = [0]
        near = (max(radii) if radii else float(est.info.get("rim_r", 0.5 * est.size[0]))) + HAND_MARGIN  # [src:measured] rim radii + margin

        def go():
            if ctx.ws.claim(arm, station):
                return True
            over[0] = over[0] + 1 if not S.other_far(ctx, arm, target, near) else 0
            return over[0] >= 10

        yield from S.wait_until(ctx, go, max_steps=500)
    elif early:  # wait for the stack before grasping, not with the thing in the hand
        yield from S.claim(ctx, arm, station)
        yield from S.wait_until(ctx, lambda: S.other_far(ctx, arm, target, 0.22), max_steps=60)
        carry, drop, floor = heights()
    held = yield from S.pick(ctx, est, cands=cands, lift=0.05, retries=2, relook=prompts, regrasp=(lambda e: rim_grasps(e)) if nest else None,
                             arm=arm, only_arm=arm is not None, v_lift=tm["v_lift"] if nest else 0.010,
                             reach=lambda pos: [np.r_[target + (pos[:2] - ref), carry + pos[2] - TZ], np.r_[target + (pos[:2] - ref), drop + pos[2] - TZ]])
    if held is None:
        ctx.note("no grasp for the thing at", np.round(ref, 3).tolist())
        return None
    turn = None
    if nest and LEVEL:
        # a container pinched by its rim sags about the rim's tangent (8-37 deg on held-out bowls) and then lands askew: how far is
        # measured from the head image and the hand turns back by that much on the way
        from .. import handover as HO

        ang = held.plan.g.ang
        tangent = np.array([-np.sin(ang), np.cos(ang), 0.0])
        now = yield from HO.refit(ctx, held, prompts, about=tangent, min_iou=0.4, min_gain=0.05)
        if now.info_fit["moved"] and abs(now.info_fit["yaw"]) < np.radians(40.0):
            th = -float(now.info_fit["yaw"])
            K = np.array([[0.0, -tangent[2], tangent[1]], [tangent[2], 0.0, -tangent[0]], [-tangent[1], tangent[0], 0.0]])
            turn = np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)
            Rl = torch.tensor(turn @ held.plan.R.numpy().astype(np.float64), dtype=torch.float32)
            p_over = S.tcp_for(held, target, heights()[0], ref)
            _, ok_l = ctx.arms.solve(held.arm, tuple(p_over), Rl, ctx.q[held.arm], seeds=16, iters=50)
            if not ok_l:
                turn = None
            ctx.note("level", {"sag_deg": round(float(np.degrees(now.info_fit["yaw"])), 1), "iou": round(float(now.info_fit["iou"]), 3), "reachable": bool(ok_l)})
    if station is not None and (not early or handoff):
        yield from S.claim(ctx, held.arm, station)
        yield from S.wait_until(ctx, lambda: S.other_far(ctx, held.arm, target, 0.22), max_steps=60)
    carry, drop, floor = heights()
    yield from S.transport(ctx, held, target, carry, drop, ref_xy=ref if nest else np.array(held.est.centre), release_cmd=release_cmd,
                           v=tm["v_carry"] if nest else 0.012, v_down=tm["v_down"] if nest else 0.008, lim=tm["lim"] if nest else 0.035,
                           rise=0.055 if nest else 0.05, touch_floor=floor, touch_reading=not nest, turn=turn,
                           open_after=tm["open_after"] or not nest or station is None)
    if station is not None:
        yield from S.retreat(ctx, held.arm)  # (the hand opens fully on the way)
        ctx.ws.release(held.arm, station)
    if held.lost:
        return None
    held.est.info["rest"] = None if held.touch is None or held.touch[0] is None else held.touch[1] - TZ  # where its bottom met the stack
    return held.est


class Stacker:
    """One stack of things found with the SAM 3 `prompts`: first() builds it from the first look; check() / repair() are the
    script's own judgement and fix for skills.work_until_done (look; move what is not on the stack).
    parallel: the things left and right of the stack are fetched by the two arms at the same time (each measures and grasps its own;
    only one hand at a time is over the stack: station lock "stack").
    fast: the quicker timing for nested things (FAST above) instead of the old one.
    bind: the instruction's count is binding. The n_want best matches of the first look are the things meant; whatever else that look
          found (clutter that looks a little like them) is remembered by where it stands and never taken in a later round, nor is
          anything that matches the prompt much worse than they did. (Official stack_bowls_random V1R: with clutter on the table the
          later rounds went after such things, also when the stack was already complete.)
    self.stack = dict(xy, top (height of the stack's top above the table), bottom (of its top member), n, h0 (base height), h_top
    (height of the top member)) or None."""

    def __init__(self, ctx, prompts, n_want=3, nest=False, parallel=True, fast=False, bind=False):
        self.prompts, self.n_want, self.nest, self.parallel = list(prompts), n_want, nest, parallel
        fast = bool(int(FORCE["fast"])) if FORCE["fast"] is not None else fast
        self.bind = bool(int(FORCE["bind"])) if FORCE["bind"] is not None else bind
        self.tm = FAST if fast else SLOW
        self.rel = 0.02 if nest else 0.004  # lower to this far above where it should rest (nested: then on until it touches; solid: let go)
        self.tol = 0.06 if nest else 0.035  # how close to the stack's axis a mask's ray has to pass to count as on the stack
        self.stack = None
        self.meant = None  # bind: (the lowest score among the things meant, [xy of what the first look found besides them])
        self.radii = []  # measured rim radii (nested things)
        self.tries = []  # [(xy, n)] places loose things were taken from, and how often
        self.seen = []  # xy of the things the last look found (the check looks from where the hands are only if it sees these places)
        self.rounds = 0

    # ------------------------------------------------------------------ heights and bookkeeping

    def step(self):
        """How much higher the next nested one's bottom sits than the top member's: the nesting step NEST0 (a placement correction)."""
        return NEST0

    def heights(self):
        st, tm = self.stack, self.tm
        rest = st["bottom"] + self.step() if self.nest else st["top"]  # where the next one's bottom will rest
        # nested: how deep one sits in the other is not known before it has been measured (wall thickness, shape): let go DROP above
        if self.nest and DROP > 0:  # released above the stack: a container that hangs askew can still slide level down the walls below
            return TZ + st["top"] + tm["clear"], TZ + rest + DROP, None
        return TZ + st["top"] + (0.065 if self.nest else 0.04), TZ + rest + self.rel, (TZ + st["bottom"] + 0.006) if self.nest else None

    def add(self, est):
        st = self.stack
        rest = st["bottom"] + self.step() if self.nest else st["top"]
        if self.nest and est.info.get("rest") is not None:  # measured when it touched
            rest = max(st["bottom"] + 0.003, min(float(est.info["rest"]), st["top"]))
        st.update(bottom=rest, top=rest + est.height, h_top=est.height, n=st["n"] + 1)

    # ------------------------------------------------------------------ one look, one round of moves

    def look(self, ctx):
        """See the things and tell which of them are off the stack. -> (found, loose)."""
        found = yield from S.see(ctx, self.prompts, threshold=0.3)
        if self.bind and found:
            if self.meant is None:
                self.meant = (min(f.score for f in found[: self.n_want]), [np.array(f.xy[:2], dtype=np.float64) for f in found[self.n_want :]])
                if self.meant[1]:
                    ctx.note("not meant", [np.round(o, 3).tolist() for o in self.meant[1]])
            else:  # halfway between how well the things meant matched and the detection threshold
                keep = [f for f in found if f.score >= 0.5 * (self.meant[0] + 0.3) and all(np.hypot(f.xy[0] - o[0], f.xy[1] - o[1]) > 0.06 for o in self.meant[1])]
                if len(keep) < len(found):
                    ctx.note("left alone", len(found) - len(keep), "of", len(found))
                found = keep
        st = self.stack
        loose = found[: self.n_want] if st is None else [f for f in found if not on_stack(ctx.head, f.mask, st["xy"], st["top"], self.tol)]
        if st is not None:
            given_up = [f for f in loose if any(k >= GIVE_UP and np.hypot(f.xy[0] - p[0], f.xy[1] - p[1]) < 0.06 for p, k in self.tries)]
            if given_up:
                ctx.note("left alone: taken from there", GIVE_UP, "times", len(given_up))
                loose = [f for f in loose if f not in given_up]
            if self.bind:
                loose = loose[: max(self.n_want - 1, 0)]
        self.seen = [np.array(f.xy[:2], dtype=np.float64) for f in found]
        ctx.note("round", self.rounds, "seen", len(found), "loose", len(loose))
        return found, loose

    def _tried(self, f):
        for k, (p, n) in enumerate(self.tries):
            if np.hypot(f.xy[0] - p[0], f.xy[1] - p[1]) < 0.06:
                self.tries[k] = (p, n + 1)
                return
        self.tries.append((np.array(f.xy[:2], dtype=np.float64), 1))

    def moves(self, ctx, found, loose):
        """One round of moves from a look: measure the stack again if something is off it, set up the base if there is none, fetch the
        loose ones. -> False when nothing could be done (fewer than two things and no stack, no spot for a base, no base measured)."""
        nest, prompts, st = self.nest, self.prompts, self.stack
        self.rounds += 1
        if not loose or (st is None and len(loose) < 2):
            return False
        yield from S.scene(ctx)  # coarse shapes of everything: arm clearance (and the sizes of the things for a base's spot)
        if st is not None and self.rounds > 1:
            # something is off the stack although every move was made: the stack is not what the bookkeeping says. Measure it again
            # (one low look at the thing standing on the stack's spot) before putting anything more on it
            mine = [f for f in found if on_stack(ctx.head, f.mask, st["xy"], st["top"], self.tol)]
            if mine:
                e = yield from S.inspect(ctx, mine[0], prompts, looks=("low",))
                if e is not None and e.ok and e.height_seen >= 0.5:
                    h_top = st.get("h_top", st["h0"])
                    n_now = 1 + int(round(max(e.height - st["h0"], 0.0) / NEST0)) if nest else max(1, int(round(e.height / max(st["h0"], 1e-3))))
                    ctx.note("stack measured again", {"top": round(e.height, 3), "was": round(st["top"], 3), "n": n_now, "counted": st["n"]})
                    st.update(top=e.height, bottom=max(e.height - h_top, 0.0) if nest else 0.0, n=n_now)
        if st is None:
            central = [f for f in loose if abs(f.xy[0]) <= 0.2 and f.xy[1] <= 0.02]  # [src:calib] where both arms reach straight down
            if central:
                base = min(central, key=lambda f: abs(f.xy[0]) + 0.3 * sum(np.hypot(f.xy[0] - g.xy[0], f.xy[1] - g.xy[1]) for g in loose))
                got = yield from _measure(ctx, base, prompts, nest, radii=self.radii)
                if got is None:
                    return False
                st = self.stack = {"xy": got[1], "top": got[0].height, "bottom": 0.0, "n": 1, "h0": got[0].height, "h_top": got[0].height}
            else:  # nothing where both arms reach: carry the one nearest the middle to a free spot there; that is where it then stands
                base = min(loose, key=lambda f: abs(f.xy[0]))
                got = yield from _measure(ctx, base, prompts, nest, radii=self.radii)
                if got is None:
                    return False
                own_r = float(got[0].info.get("rim_r", 0.5 * got[0].size[0]))  # [src:measured] the base's rim radius / half its length
                others = [f for f in loose if f is not base]
                for f in others:  # [src:measured] each other thing's radius from its coarse shape (head mask + monocular height)
                    c, _ = S.coarse_of(ctx, f.mask)
                    f.r = 0.5 * float(c.size[0]) if c.ok else own_r
                site = _site(others, own_r)
                if site is None:
                    ctx.note("no spot for the base")
                    return False
                ctx.note("move base to", np.round(site, 3).tolist())
                self._tried(base)
                est = yield from _move(ctx, base, prompts, nest, site, lambda: (TZ + 0.10, TZ + (0.012 if nest else 0.004), (TZ + 0.001) if nest else None),
                                       0.5 if nest else 1.0, tm=self.tm, got=got)
                if est is None:
                    return True
                st = self.stack = {"xy": site, "top": est.height, "bottom": 0.0, "n": 1, "h0": est.height, "h_top": est.height}
            ctx.note("base", np.round(st["xy"], 3).tolist(), "h", round(st["top"], 3))
            loose = [f for f in loose if f is not base]
        loose.sort(key=lambda f: np.hypot(f.xy[0] - st["xy"][0], f.xy[1] - st["xy"][1]))

        def fetch(arm, items):
            """One arm's share: its things one after the other; over the stack only with the lock."""
            n = 0
            for f in items:
                self._tried(f)
                est = yield from _move(ctx, f, prompts, nest, st["xy"], self.heights, 0.45 if nest else 1.0, arm=arm, station="stack", tm=self.tm,
                                       radii=self.radii)
                if est is None:
                    ctx.ws.release(arm, "stack")
                    yield from S.retreat(ctx, arm)
                    continue
                self.add(est)
                if ctx.shell.hook:  # development: where everything really is after each placement
                    ctx.shell.hook("all", ctx, {"tag": f"placed {st['n']}"})
                n += 1
            return n

        if self.parallel:
            for a in (0, 1):  # both hands off the stack before the two shares start
                if float((ctx.q[a] - ctx.shell.q_wide[a]).abs().max()) > 0.05:
                    yield from S.retreat(ctx, a)
            left = [f for f in loose if f.xy[0] < st["xy"][0]]
            right = [f for f in loose if f.xy[0] >= st["xy"][0]]
            yield from ctx.parallel(fetch(0, left), fetch(1, right))
        else:
            for f in loose:
                self._tried(f)
                est = yield from _move(ctx, f, prompts, nest, st["xy"], self.heights, 0.45 if nest else 1.0, tm=self.tm,
                                       radii=self.radii)
                if est is not None:
                    self.add(est)
        return True

    # ------------------------------------------------------------------ the script's parts

    def first(self, ctx):
        """The first look and round of moves (the arms are left where the last move ended)."""
        yield from S.observe_pose(ctx)
        found, loose = yield from self.look(ctx)
        did = yield from self.moves(ctx, found, loose)
        return did

    def check(self, ctx):
        """work_until_done's check: every thing meant stands on the stack (head camera). Looks from where the hands are when the head
        camera sees the stack and the places of the things seen last; otherwise the hands go to the observation pose first.
        -> (done, (found, loose))."""
        st = self.stack
        pts = []
        if st is not None:
            r = max(self.radii) if self.radii else 0.05
            pts += [np.r_[st["xy"][0] + r * math.cos(a), st["xy"][1] + r * math.sin(a), TZ + st["top"]] for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
        pts += [np.r_[p[0], p[1], TZ + 0.02] for p in self.seen]
        if not pts or not S.head_sees(ctx, pts)[0]:
            yield from S.observe_pose(ctx)
        found, loose = yield from self.look(ctx)
        if ctx.shell.hook:  # development: where everything really is when the check decides
            ctx.shell.hook("all", ctx, {"tag": "check " + ("done" if st is not None and not loose else "not done")})
        return (self.stack is not None and not loose), (found, loose)

    def repair(self, ctx, what):
        """work_until_done's repair: one round of moves from the check's look. -> False when nothing could be done."""
        found, loose = what
        did = yield from self.moves(ctx, found, loose)
        return did
