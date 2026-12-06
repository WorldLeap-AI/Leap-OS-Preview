"""'Lift the basket more than N cm, identify the target object on the conveyor according to the image on the board, pick it up, and
place it into the basket.'

Everything rides a moving belt. Three sub-scripts run side by side (ctx.parallel):
- the watcher looks with the head camera every few steps: the board's photo (confirmed over two looks: a board stands still), the
  basket and its handle, every thing on the belt as a track in the belt's frame, the belt's velocity fitted to the tracks, each
  track's appearance similarity to the photo, the target;
- the right hand lifts the basket first (as the instruction says): it meets the handle's top bar as the basket rides past (level hand,
  fingers above and below the bar, coming in from the robot's side, moving with the belt), lifts it well over N cm and turns it a
  quarter turn so that one half of it is free above, in front of the robot;
- the left hand holds its wrist camera over the belt, looking straight down: the target rides through its view, and those looks from
  above together with the head camera's views (all moved into the belt's frame) give its shape; the hand then meets it further down
  the belt (rdskills.belt_move: a timed grasp that rides along), lifts it, carries it over the basket's free half and lets it go.
Inputs: head and wrist RGB, joints, the instruction; the robot model and camera calibration; SAM 3 and Depth Anything V2 (its DINOv2
encoder also gives the appearance features). Nothing from assets, layouts or the simulator.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch

from .. import belt_move as BM
from .. import belt_see as BS
from .. import calib
from ..cameras import robot_mask
from ..ground import script
from ..motion import Grip, JointMove, Line
from .. import skills as SK
from . import _pick_from_conveyor_by_image_done as DN
from . import _pick_from_conveyor_by_image_ears as EA
from . import _pick_from_conveyor_by_image_clearpath as CP
from . import _pick_from_conveyor_by_image_move as M
from . import _pick_from_conveyor_by_image_preview as PV
from . import _pick_from_conveyor_by_image_parallax as PX
from . import _pick_from_conveyor_by_image_slant as SL
from . import _pick_from_conveyor_by_image_route as RT
from . import _pick_from_conveyor_by_image_present as PR
from . import _pick_from_conveyor_by_image_see as V
from . import _pick_from_conveyor_by_image_track as T

LEFT, RIGHT = 0, 1
LOOK_EVERY = 4  # head looks every this many steps (one SAM 3 encoding each: the dearest thing the script does)
BAR_OPEN = calib.open_cmd(0.033)  # fingers ~6.6 cm apart: the lower one passes under the bar with the hand's centre line above its top
DWELL = 4  # steps between the commanded arrival and closing: the arm trails its joint targets (the basket hand also settles onto the bar)
HELD_BAR = 0.03  # gripper reading with the bar between the pads (an empty hand reads < 0.006)
HELD_ITEM = 0.006
SAG = 0.05  # [src:rl] m over the instruction's N cm at which the hand holds the bar over where the basket rode while the left hand
# loads it (V5R's hold; higher, the left hand often cannot reach over it: dev runs with N + 10 cm found no hold pose 3 times in 10)
HOLD_MIN = 0.13  # [src:rl] m: the bar is held at least this high over where the basket rode while it is loaded (V5R's hold)
LOADED_LIFT = 0.05  # [src:rl] m the hand lifts the basket once a thing has been let go into it: held by its handle it hangs down at
# its free end, more with a thing in it (V5R raised it this much only when the episode was still running 25 steps after a release:
# in 935 recorded episodes that came 88 times and 7 of them succeeded right after it; here it follows the look into the basket)
# the left wrist camera's look from above: upstream of where the left hand grasps (in front of its base, where it reaches furthest
# across the belt). From the last look the hand still needs its joint move to the start of the catch (20-30 steps) and the catch's
# own way in (~32 steps): ~0.25 m of belt travel.
LOOK_X = -0.54
LOOK_HS = (0.30, 0.27)  # camera height over the belt (the fingertips stay ~0.2 m over it: above anything that rides it)
LOOK_Y = (-0.02, 0.05)  # how far across the belt the arm can hold the camera looking straight down (robot model: no solution beyond)
LOOK_Y0 = 0.02  # ... and where it is held: from there the image spans the belt's width (robot model:
# y -0.16 .. +0.20 at belt height) and the arm hides the least of the belt from the head camera (1% of the lane, at its far upstream end)
LOOK_V0 = 0.18  # rad a step for the first move to the look pose
AGAIN_MORE = 0.04  # a second try may end this much further down the belt than X_LAST ...
AGAIN_Y = 0.09  # ... for a thing riding at least this far across the belt (the held basket hangs over the belt's near edge: its corner
# is then 14 cm from the hand's centre, and the hand reaches 9 cm along its closing axis)
LOOK_SPAN = (-0.10, 0.03)  # a thing this far (along the belt) from under the camera gets its looks from above
N_TOP = 3  # whole looks from above wanted per thing (spread over the pass)
LOOK_AT = (-0.094, -0.060, -0.035, -0.015, 0.005)  # ... a look when the thing is this far (along the belt) from under the camera, or further
# on: at most these many, fewer once N_TOP of them show the whole thing (a long thing on the belt's far side is cut by the image
# edge until it is nearly under the camera)
N_PLAN = 2  # whole looks from above after which the catch is planned (the third still comes if the thing is not the target yet)
SPAN_OFF = 0.02  # m: a top grasp whose centre lies within this of the outline's centre takes the thing through its middle
DROP_FRAC = 0.20  # [src:rl] where the left hand lets go, as a share of the basket's measured length from the handle's bar: the spot V5R let
# go at (its releases counted 549 of 629 times in 935 recorded episodes), a little nearer the bar than the free half's middle (0.25),
# where the floor of a basket that hangs down at its free end is
WIDE = 0.085  # [src:calib] m: a thing whose outline is wider than this on its narrowest side is wide for the hand (it opens ~0.087)
PART = 0.4  # a look whose mask has less than this share of the thing's largest mask caught a part of it (a wheel, a print)
# where the left hand meets things, x on the belt. A second try needs ~14 cm of belt after a failed one (V3R met at -0.28 first and
# had room for one once in 11 failed catches), and a low thing on the belt's far side is in reach only at -0.32 or before; but
# "the earliest place the arm reaches" as the first choice took whatever grasp was possible at -0.36 (held-out s101/s102 with
# that order: 4 rim pinches and a back-leaning grasp where V3R took plain top grasps and held 4 of the 5): the grasp comes
# first (see _plan_catch), the place only one step up the belt
MEETS = {LEFT: (-0.32, -0.28, -0.24, -0.36, -0.20)}
AGAIN_STEP = 0.02
SANE_OFF = 0.07  # m: a shape whose centre lies further than this from where the head track puts the thing is not the thing's
SANE_SIZE, SANE_HEIGHT = 0.30, 0.20
FOUND_MOVED = (0.02, 0.09)  # m: found again this far from where it should be = pushed there by the failed grasp (less: noise; more: not it)
X_LAST = -0.16  # no meeting further down the belt than this (the held basket hangs beyond)
BAR_AGREE_N = 3  # [src:hand-set] earlier handle looks a new one may agree with (two in a row before)
BLOCKED = 0.035  # m: the hand this far above its path for three steps on the way down = it sits on the thing
MAX_TRIES = 3
WIDE_N, WIDE_TRY = 20, 8  # [src:hand-set] the last planning call of a thing: this many grasps of a kind (all the library makes), this many tries of the path (library: 6, 4)
RISE_ABOVE, RISE_V = 0.015, 0.03  # [src:rl] the basket hand waits this far above the bar's measured height, m per step of its rise there (round 3:
# baskets held 91% -> 96% on two sets of new seeds, outcome)


def _bar_note(b):
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in b.items() if k != "ext"}


@script(r"lift the basket more than (?P<cm>\d+(?:\.\d+)?) ?cm,? identify the target (?:object|item|thing) on the (?P<surface>[a-z ]+?) according to the "
        r"(?P<picture>image|picture|photo) on the (?P<board>[a-z]+)")
def basket_then_pictured_object(ctx, cm, surface, picture, board):
    B = T.Belief()
    B.need_cm = float(cm) / 100.0
    B.item_prompts = BS.surface_prompts(surface)
    B.photo_words = V.photo_prompts(picture, board)
    B.present_request = None
    B.basket_up = None  # dict once the basket is held up: H (bar centre), beta, free half centre, rim height
    B.basket_lift_k = None  # step at which the basket leaves the belt (planned)
    B.dropped_t = None
    B.dropped = None  # the last release: which track, when, what the look into the basket saw, its likeness to the photo
    B.handle_head = None
    B.bar_meas = []
    B.last_bar_why = None
    B.watching = True
    B.local_reference=None
    B.local_frames=[]
    B.up = PV.Upstream()  # what the look up the belt found
    ctx.mem["belief"] = B
    ctx.result.update(target=None, basket="none", item="none")
    yield from ctx.parallel(watcher(ctx, B), basket_arm(ctx, B), target_arm(ctx, B))


# ------------------------------------------------------------------------------------------------------------------ watcher


def watcher(ctx, B):
    first = True
    next_look = 1
    while True:
        if ctx.t >= next_look and B.watching and not (B.frozen and ctx.mem.get(f"phase{RIGHT}") == "hold"):  # (no looks while the left hand is at its catch)
            t = ctx.t  # the step this image belongs to (a job may take longer than a step)
            rgb = ctx.rgb("cam_head").copy()
            robot = robot_mask(ctx.head, ctx.arms, ctx.q)
            board = B.photo.board_mask if B.photo is not None else None
            words = list(B.photo_words) if B.photo is None else None
            look = yield from ctx.call(T.look_job, ctx.head, rgb, robot, t, B.item_prompts, belt=B.belt, board=board, photo_words=words,
                                       want_depth=B.bar is None)
            if B.belt is None:
                B.belt = look["belt"]
            if B.photo is None:
                B.photo_looks.append((t, look.get("photo_cands") or []))
                cand = V.confirm_photo(B.photo_looks)
                if cand is not None:
                    B.photo = yield from ctx.call(T.photo_job, rgb, cand)
                    if B.photo is not None:
                        ctx.note("photo", B.photo.info)
                        ctx.result["photo"] = B.photo.info
            B.update(t, look)
            bk = look.get("basket")
            if bk is not None and bk.get("handle") is not None and not bk.get("occluded") and not B.basket_frozen:
                B.handle_head = (bk["handle"], t)
            if B.bar is None and bk is not None and look.get("depth") is not None and bk["contact"] is not None:
                g = T.basket_geometry(ctx.head, look["depth"], bk["mask"], bk["handle"], bk["contact"])
                if g is not None:
                    B.bar = g
                    ctx.note("basket geometry", _bar_note(g))
            if first:
                ctx.note("first look", {"things": len(look["dets"]), "basket": bk is not None, "photo_cands": len(look.get("photo_cands") or [])})
                first = False
            # target
            if B.photo is not None and B.items.v is not None and not B.frozen:
                tr, why = B.choose_target(t, x_last=LOOK_X - 0.02)
                decision=getattr(B.up,"new_local_decision",None)
                if decision is not None and decision!=getattr(B.up,"last_logged_decision",None):
                    ctx.note("L local identity decision",dict(choice=decision[0],native=decision[1],up=decision[2]))
                    B.up.last_logged_decision=decision
                if B.up.looks and getattr(B.up, "linked", None):
                    for row in B.up.linked:
                        ctx.note("upstream thing in view", {"track": row[1], "thing": row[2], "off": row[3], "alike": row[4]})
                    B.up.linked = []
                if B.up.looks and why.split(":")[0].split(" (")[0][:24] != getattr(B, "why_last", None):
                    B.why_last = why.split(":")[0].split(" (")[0][:24]
                    ctx.note("choice", why, getattr(B.up, "table", None))
                if tr is not None and tr.id != B.target:
                    ctx.note("target", tr.id, why, [(x.id, None if B.score(x) is None else round(B.score(x), 3), len(x.good())) for x in B.riders()])
                    B.target = tr.id
                    ctx.result["target"] = {"track": tr.id, "why": why}
            if t % 100 < LOOK_EVERY:
                print(f"[conveyor] env {ctx.i} t {t} v {None if B.items.v is None else np.round(B.items.v * 1000, 2).tolist()} target {B.target} "
                      f"basket {ctx.result.get('basket')} item {ctx.result.get('item')} phases {ctx.mem.get('phase0')}/{ctx.mem.get('phase1')}", flush=True)
            if t % 30 == 0 or t <= 12:
                v = B.items.v
                ctx.note("belief", {"v": None if v is None else np.round(v * 1000, 3).tolist(), "v_basket": None if B.v is None else np.round(B.v * 1000, 3).tolist(),
                                    "things": [(x.id, np.round(x.pos_at(t, v, key="base"), 3).tolist(), None if B.score(x) is None else round(B.score(x), 3))
                                               for x in B.riders(min_obs=2)],
                                    "basket": None if not B.basket.p else np.round(B.basket.p[-1], 3).tolist()})
            busy = ctx.mem.get(f"phase{RIGHT}") in ("ride", "in")
            next_look = t + (2 if busy else LOOK_EVERY)
        yield


def _note_reach(ctx, arm, p_cmd, what):
    """Where the hand is against where it was sent (the arm trails its targets), and in development the true pose of what is there."""
    p, _ = ctx.arms.fk(arm, ctx.q[arm])
    p = p.numpy().astype(np.float64)
    ctx.note(what, {"tcp": np.round(p, 4).tolist(), "cmd": np.round(np.asarray(p_cmd), 4).tolist(), "err_mm": np.round(1000 * (p - np.asarray(p_cmd)), 1).tolist()})






# ------------------------------------------------------------------------------------------------------------------ right hand: basket


def basket_arm(ctx, B):
    clock = lambda: ctx.t  # noqa: E731
    # straight away: the hand turns into the handle grasp's pose and waits in front of the robot near the handle's height; from there
    # its wrist camera looks along the belt, level with the handle
    for _ in range(10):  # the first looks give a coarse (monocular) height of the handle; the wrist camera waits level with it
        if B.bar is not None:
            break
        yield
    if B.bar is not None:
        z_ready = float(B.bar["z_top"]) + T.BAR_ABOVE
    else:  # nothing measured yet: wait at the hand's own height
        z_ready = float(ctx.arms.fk(RIGHT, ctx.q[RIGHT])[0][2])
    q_ready = yield from ctx.call(M.ready_pose, ctx.arms, ctx.q[RIGHT].clone(), z_ready, pool="cpu")
    if q_ready is not None:
        yield from ctx.run({RIGHT: JointMove(q_ready, BAR_OPEN, v=0.13, tol=0.02, cap=40, what="ready")})
    n_try, moved = 0, 0
    while True:
        if B.v is not None and len(B.basket.t) >= 2 and B.basket.mask is not None:
            far = B.bar_at(ctx.t) if B.bar is not None else None
            if far is not None and far[0] < -0.10 and n_try == 0:
                # the basket still rides well to the left of this hand: its wrist camera sees the handle end-on and partly cut from
                # here (held-out s101: the bar then came out 5-7 cm off across the belt and the hand closed beside it, twice of twice);
                # the hand meets it on its own side anyway, so the measurement waits until it is nearer
                yield
                continue
            ok = yield from look_bar(ctx, B, "ready", need_agree=True)
            if ok:
                break
            n_try += 1
            if n_try >= 3 and moved < 2 and B.bar is not None and B.last_bar_why in ("the handle runs out of the wrist image",
                                                                                      "no handle in the wrist image", "weak handle in the wrist image"):
                # the handle is not (all) in the wrist camera's view from here: put the camera level with the bar about 35 cm in front of
                # where it will be (coarse monocular estimate), looking at it, and measure again
                aim = B.bar_at(ctx.t + 14)
                cam_pos = aim + np.array([0.08 if moved == 0 else -0.06, -0.34, 0.02])
                got = yield from ctx.call(ctx.rig.solve_view, RIGHT, cam_pos, aim, ctx.q[RIGHT].clone(), pool="cpu")
                moved += 1
                if got is not None:
                    ctx.note("R bar look pose", {"cam": np.round(cam_pos, 3).tolist(), "aim": np.round(aim, 3).tolist()})
                    yield from ctx.run({RIGHT: JointMove(got[0], BAR_OPEN, v=0.13, tol=0.02, cap=25, what="bar_look")})
                    B.bar_meas = []
                    continue
            if n_try >= 10 and B.bar is not None:
                ctx.note("R two-view bar failed: monocular estimate")
                break
            # While it waits for the second look, the hand rises to the bar's height as the first look measured it. The ready pose
            # was taken at a coarse (monocular) guess of that height, often several cm low, and from a low pose the joint move to a
            # basket that still comes towards the hand ran the lower finger into the basket's near wall (simulator truth beside the
            # previous version on held-out seeds: 40 of 440 baskets not held, most of them pushed 2-10 cm that way before the grasp).
            rise = None
            if B.bar_meas:
                pr, Rr = ctx.arms.fk(RIGHT, ctx.q[RIGHT])
                pr = pr.numpy().astype(np.float64)
                dz = float(B.bar_meas[-1]["z_top"]) + T.BAR_ABOVE + RISE_ABOVE - float(pr[2])
                if 0.008 < dz < 0.15:
                    rise = Line(ctx.arms, RIGHT, ctx.q[RIGHT], pr, pr + np.array([0.0, 0.0, dz]), Rr, BAR_OPEN, v=RISE_V, cap=2, what="rise")
            if rise is not None and rise.ok:
                waited = [0]  # (the wait is three steps as before, however far the hand has got: it goes on rising at the next wait)

                def three():
                    waited[0] += 1
                    return "waited" if waited[0] >= 3 else None

                yield from ctx.run({RIGHT: rise}, until=three)
            else:
                yield from ctx.steps(3)
        else:
            if ctx.t % 10 == 0:  # (p_belt c13 diagnostic: why the basket hand still waits)
                ctx.note("R waiting for the basket", {"v": B.v is not None, "n_track": len(B.basket.t), "mask": B.basket.mask is not None,
                                                      **dict(getattr(B, "basket_seen", None) or {})})
            yield
    tries = 0
    plan = None
    while tries < 3:
        plan = yield from ctx.call(M.plan_basket, ctx.arms, ctx.q[RIGHT].clone(), ctx.t, B.bar_at, B.v.copy(), pool="cpu", settle=B.bar_drop(),
                                   bar_yaw=B.bar.get("yaw") if B.bar is not None else None)
        if plan is None:
            ctx.note("R no basket plan", {"bar": None if B.bar_at(ctx.t) is None else np.round(B.bar_at(ctx.t), 3).tolist()})
            p = B.bar_at(ctx.t)
            if p is not None and p[0] > 0.45:
                break
            yield from ctx.steps(6)
            continue
        ctx.note("R basket plan", {"meet": plan.k_meet, "now": ctx.t, "x": round(plan.x_meet, 3), "beta": plan.beta})
        B.basket_lift_k = plan.k_close
        yield from ctx.run({RIGHT: JointMove(plan.q_ride, BAR_OPEN, v=0.13, tol=0.02, cap=max(10, plan.k_ride - ctx.t + 15), what="to_basket")})
        while ctx.t < plan.k_ride:
            yield
        # ride along behind the bar; look at it with the wrist camera (level with it) and the head camera at the same moment
        ctx.mem[f"phase{RIGHT}"] = "ride"
        B.basket_frozen = True
        f = M.Follow(ctx.arms, RIGHT, clock, plan.fns["ride"], plan.R, lambda k: BAR_OPEN, plan.k_ride + 3, ctx.tq[RIGHT], what="ride")
        yield from ctx.run({RIGHT: f})
        yield from look_bar(ctx, B, "ride", max_change=0.04)
        ctx.mem[f"phase{RIGHT}"] = "in"
        kc = plan.k_meet + DWELL

        def grip_fn(k, kc=kc):
            return BAR_OPEN if k < kc else max(0.0, BAR_OPEN * (1.0 - (k - kc) / 4.0))

        f0 = M.Follow(ctx.arms, RIGHT, clock, plan.fns["path"], plan.R, grip_fn, kc, ctx.tq[RIGHT], what="in")
        yield from ctx.run({RIGHT: f0}, "basket_in")
        _note_reach(ctx, RIGHT, plan.fns["path"](ctx.t), "R at bar")
        f = M.Follow(ctx.arms, RIGHT, clock, plan.fns["path"], plan.R, grip_fn, plan.k_lift, f0.q, what="close_lift")
        f.misses += f0.misses
        yield from ctx.run({RIGHT: f}, "basket_grasp")
        ctx.mem[f"phase{RIGHT}"] = "lift"
        g = float(ctx.grip[RIGHT])
        if g > HELD_BAR:
            ctx.note("R basket held", round(g, 3), "misses", f.misses)
            break
        ctx.note("R basket missed", round(g, 3), "misses", f.misses)
        tries += 1
        B.basket_lift_k = None
        B.basket_frozen = False
        back = plan.fns["path"](ctx.t) - plan.R[:, 0] * 0.12 + np.array([0.0, 0.0, 0.03])
        q_b, ok = ctx.arms.solve(RIGHT, tuple(back), torch.as_tensor(plan.R, dtype=torch.float32), ctx.q[RIGHT], seeds=12)
        yield from ctx.run({RIGHT: JointMove(q_b if ok else ctx.shell.q_wide[RIGHT], 1.0, v=0.13, cap=30, what="back_off")})
        plan = None
    if plan is None:
        ctx.result["basket"] = "not held"
        yield from ctx.steps(10 ** 6)
    ctx.result["basket"] = "held"
    # up and a quarter turn: the hand comes from +x, the half of the basket in front of the fingers is free above
    bar = B.bar
    # where the other hand lets the thing go: in the basket's free half, on the hand's own line, DROP_FRAC of the basket's length from
    # the handle's bar (the bar spans the basket's middle; the geometric middle of the free half would be a quarter).
    # [src:measured] the length and width: the basket's footprint from the head camera's first look (rescaled monocular depth); without
    # it, the handle's two-view span (the basket's width, a lower bound of its length).
    ext = bar.get("ext")
    span = bar.get("span")
    if ext:
        length, width = max(ext), min(ext)
    else:
        length = width = span if span else None
    if length:
        half = float(np.clip(DROP_FRAC * length, 0.05, 0.10))  # [src:calib] 5-10 cm: where the left hand reaches over a held basket (robot model)
        room = (half - 0.012, 0.5 * width - 0.025)  # [src:hand-set] the thing's footprint stays 1.2 cm off the bar, 2.5 cm off the side walls
    else:  # nothing measured: let go right beside the bar, where there is basket whatever its size
        half, room = 0.05, (0.03, 0.04)  # [src:hand-set]
    z0 = float(plan.fns["close"](plan.k_close)[2])
    lift_above = max(HOLD_MIN, B.need_cm + SAG)  # [src:instruction] the instruction's "more than N cm", [src:rl] with room for a basket that sags in the hand
    hold = yield from ctx.call(M.choose_hold, ctx.arms, ctx.q[RIGHT].clone(), ctx.shell.q_wide[LEFT].clone(), bar.get("rim_drop"), half, lift_above, z0,
                               pool="cpu")
    if hold is None:
        ctx.note("R no hold pose: keep it where it is")
        H, beta, q_hold = plan.fns["up"](ctx.t), plan.beta, ctx.q[RIGHT].clone()
    else:
        H, beta, q_hold = hold
        yield from ctx.run({RIGHT: JointMove(q_hold, 0.0, v=0.05, tol=0.02, cap=140, what="to_hold")}, "to_hold")
    ctx.mem[f"phase{RIGHT}"] = "hold"
    Hn, _ = ctx.arms.fk(RIGHT, ctx.q[RIGHT])
    Hn = Hn.numpy().astype(np.float64)
    d = M.bar_R(beta)[:, 0]
    thick = calib.gap_of_reading(float(ctx.grip[RIGHT]))  # [src:measured] the bar's thickness: the fingers' gap on it (gripper reading)
    B.basket_up = {"H": Hn, "beta": beta, "d": d, "half": half, "room": room, "thick": thick,
                   "rim_z": float(Hn[2] + 0.5 * thick - (bar.get("rim_drop") or 0.0)), "free": Hn[:2] + d[:2] * half, "t": ctx.t}
    ctx.note("R basket up", {"H": np.round(Hn, 3).tolist(), "beta": beta, "rim_z": round(B.basket_up["rim_z"], 3), "free": np.round(B.basket_up["free"], 3).tolist()})
    lifted = False
    while True:  # the right hand keeps the basket up (the script's check reads that its fingers are still closed on the bar)
        request = B.present_request
        if request is not None:
            B.present_request = None
            yield from ctx.run({RIGHT: request["move"]}, "present_basket", until=lambda: request["cancel"])
            hand, _ = ctx.arms.fk(RIGHT, ctx.q[RIGHT])
            hand = hand.numpy().astype(float)
            shift = hand - Hn
            Hn = hand
            bu = B.basket_up
            bu.update(H=Hn, free=bu["free"] + shift[:2], rim_z=bu["rim_z"] + shift[2], t=ctx.t)
            request["done"] = True
            if float(ctx.grip[RIGHT]) < HELD_ITEM:
                ctx.result["basket"] = "not held"
            ctx.note("R basket presented", np.round(shift, 3).tolist(), round(float(ctx.grip[RIGHT]), 3))
        got = B.dropped
        if not lifted and got is not None and (got.get("look") or {}).get("found") is not False:
            # loaded (or the look could not tell): lift it the rest of the way, once
            up = Hn + np.array([0.0, 0.0, LOADED_LIFT])
            q_up, ok = ctx.arms.solve(RIGHT, tuple(up), torch.as_tensor(M.bar_R(beta), dtype=torch.float32), ctx.q[RIGHT], seeds=12)
            if ok:
                ctx.note("R basket lifted with its load", LOADED_LIFT)
                yield from ctx.run({RIGHT: JointMove(q_up, 0.0, v=0.04, cap=40, what="lift_loaded")})
            lifted = True
        yield


def look_bar(ctx, B, when, max_change=None, need_agree=False):
    """The handle's top bar from the right wrist camera (level with it) and the head camera at the same moment (two planes through the
    bar's image lines meet in its line). Updates B.bar relative to the basket's contact point. -> True if measured."""
    from ..skills import wrist_self_mask

    wcam = ctx.wrist_cam(RIGHT)
    wrgb = ctx.rgb(calib.WRIST_NAMES[RIGHT]).copy()
    wself = wrist_self_mask(ctx, RIGHT)
    hrgb = ctx.rgb("cam_head").copy()
    t_img = ctx.t
    head_prev = None
    if B.handle_head is not None and B.v is not None and t_img - B.handle_head[1] <= 30:
        dt = t_img - B.handle_head[1]
        head_prev = (B.handle_head[0], np.array([B.v[0] * dt, B.v[1] * dt, 0.0]))
    near = B.bar_at(t_img) if B.bar is not None else None
    res, info = yield from ctx.call(T.bar_two_views_job, ctx.head, hrgb, B.basket.mask, wcam, wrgb, wself, head_prev=head_prev, near=near)
    B.last_bar_why = info.get("why") if res is None else None
    if res is None:
        ctx.note(f"R bar ({when}) not measured", info)
        return False
    c = B.basket.at(t_img, B.v)
    new = {"dx": res["x"] - c[0], "dy": res["y"] - c[1], "z_top": res["z_top"]}
    if need_agree:  # two looks a few steps apart must agree (relative to the basket's contact point) before the first one is used
        # p_belt c14: with any of the last BAR_AGREE_N looks, not only the one before: some looks alternate between the bar and a wrong
        # reading 12-16 cm further across (dev seeds 322 l026, 320 l027, 324 l019: never two in a row alike, the basket rode out of reach)
        prev = B.bar_meas[-BAR_AGREE_N:]
        B.bar_meas.append(new)
        if not any(max(abs(new[k] - p_[k]) for k in new) <= 0.015 for p_ in prev):
            ctx.note(f"R bar ({when}) measured, waiting for a second look to agree", {k: round(float(v), 4) for k, v in new.items()})
            return False
    if B.bar is not None and max_change is not None and str(B.bar.get("source", "")).startswith("two views"):
        old = B.bar_at(t_img)
        moved = float(np.linalg.norm([res["x"] - old[0], res["y"] - old[1], res["z_top"] - B.bar["z_top"]]))
        if moved > max_change:
            ctx.note(f"R bar ({when}) {moved * 100:.1f} cm from the estimate: not taken", info)
            return False
    if B.bar is None:  # no monocular look: the rim's drop and the footprint are unknown (the drop then lets go above the handle's top)
        B.bar = {"rim_drop": None, "ext": None}
    B.bar.update(new, source=f"two views ({when})", span=info.get("span"), yaw=info.get("yaw"))
    ctx.note(f"R bar ({when})", {k: round(float(v), 4) for k, v in new.items()}, info)
    return True


# ------------------------------------------------------------------------------------------------------------------ left hand: target


def _lane_y(ctx, B, t):
    """Where across the belt things ride (for the wrist camera's look from above): the middle of the riders seen so far, else the
    basket's own line (its handle's bar is over its middle), else None."""
    ys = [float(np.median([d.xy[1] for d in x.good()])) for x in B.riders(min_obs=2)]
    if ys:
        return float(np.median(ys))
    if B.bar is not None and B.basket.p and B.bar.get("dy") is not None:
        return float(B.basket.p[-1][1] + B.bar["dy"])
    return None


def _look_pose(ctx, y, q_near):
    """Joints that hold the left wrist camera over the belt at (LOOK_X, y) looking straight down, of the roll solutions the one nearest
    q_near. -> (q, cam xy) or None."""
    for y_ in (y, y - 0.03, y + 0.03, y - 0.06):
        for h in LOOK_HS:
            for dx in (0.0, 0.03):
                tgt = np.array([LOOK_X + dx, y_, calib.TABLE_Z])
                got = ctx.rig.solve_view(LEFT, tgt + np.array([0.0, 0.0, h]), tgt + np.array([0.0, 1e-4, 0.0]), q_near,
                                         rolls=(0.0, 0.8, -0.8, 1.57, -1.57, 2.4, -2.4, 3.14))
                if got is not None:
                    return got[0], (LOOK_X + dx, y_)
    return None


def target_arm(ctx, B):
    from ..skills import wrist_self_mask

    qw = ctx.shell.q_wide[LEFT]
    look = {"q": None, "xy": None, "failed": None}

    def at_look_pose():
        return look["q"] is not None and float((ctx.q[LEFT] - look["q"]).abs().max()) < 0.06

    def to_look_pose(y=None, v_move=0.13):
        """Hold the wrist camera over the belt: over the line of the next thing to ride through its view (y), else where things ride
        (the image spans ~0.18 m either side of the camera at belt height, less at a tall thing's top)."""
        if y is None:
            if look["q"] is not None:
                y = look["xy"][1]
            else:
                y = _lane_y(ctx, B, ctx.t)
        if y is None:
            return
        y = float(np.clip(y, *LOOK_Y))
        if look["q"] is not None and abs(y - look["xy"][1]) < 0.035:
            if not at_look_pose():
                yield from ctx.run({LEFT: JointMove(look["q"], 1.0, v=0.13, tol=0.02, cap=45, what="look_pose")})
            return
        if look["failed"] is not None and abs(y - look["failed"]) < 0.02:
            return
        got = yield from ctx.call(_look_pose, ctx, y, ctx.q[LEFT].clone(), pool="cpu")
        if got is None:
            ctx.note("L no look pose", round(y, 3))
            look["failed"] = y
            return
        look["q"], look["xy"] = got
        ctx.note("L look pose", {"cam_xy": np.round(got[1], 3).tolist()})
        yield from ctx.run({LEFT: JointMove(look["q"], 1.0, v=v_move, tol=0.02, cap=45, what="look_pose")})

    # straight to the look pose, a free move at a brisker pace (robot model: 31 steps from the start pose at 0.13 rad a step; held-out
    # s100: V3R went to the wide pose first, held the camera over the belt from step ~33 and so looked at the first thing 4-8 cm
    # further down the belt than at the later ones). The fingertips stay 0.2 m over the belt all the way.
    # first a look up the belt: everything that will ride past is on it already, most of it still outside the head camera's view
    q_pv = yield from ctx.call(PV.pose, ctx.rig, ctx.q[LEFT].clone(), pool="cpu")
    if q_pv is not None:
        yield from ctx.run({LEFT: JointMove(q_pv, 1.0, v=LOOK_V0, tol=0.02, cap=25, what="preview_pose")})
        for k in range(PV.N_LOOKS):
            t_img = ctx.t
            wcam = ctx.wrist_cam(LEFT)
            E_pv = ctx.rig.E(LEFT, ctx.q[LEFT])
            wrgb = ctx.rgb(calib.WRIST_NAMES[LEFT]).copy()
            found = yield from ctx.call(PV.preview_job, wcam, wrgb, wrist_self_mask(ctx, LEFT), B.item_prompts, t_img)
            ids = B.up.add(t_img, found, B.items.v if B.items.v is not None else B.v)
            if B.photo is not None:
                from . import _pick_from_conveyor_by_image_local_identity as identity
                B.local_reference,observations=yield from ctx.call(identity.observations,B.photo,B.local_reference,wrgb,found,ids)
                B.local_frames.append(observations)
                B.up.local_match=identity.certificate(B.local_frames)
                if B.up.local_match is not None:
                    ctx.note("L two views match photo details",B.up.local_match)
            ctx.note("L look up the belt", {"n": len(found), "things": [(k_, np.round(0.5 * (d["foot"] + d["mid"]), 3).tolist(), d["area"], round(d["sam"], 2), d["border"]) for k_, d in zip(ids, found)]})
            if k + 1 < PV.N_LOOKS:
                yield from ctx.steps(3)
    else:
        ctx.note("L no pose for the look up the belt")
    yield from to_look_pose(LOOK_Y0, v_move=LOOK_V0)
    if look["q"] is None:
        yield from ctx.run({LEFT: JointMove(qw, 1.0, v=0.13, tol=0.03, cap=60, what="watch_pose")})
    st = {"attempts": 0, "no_catch": 0}  # catches made (a second try at a thing comes only while this is under MAX_TRIES)
    tops = {}  # track id -> [(View, step) or None] looks from above

    def work(ctx, what=None):
        """The work, also the repair for skills.work_until_done: watch the belt from the look pose, catch the best match of the
        photo as it comes, carry it over the basket, let it go and look into the basket. -> True after a release (or a drop that
        failed), False when there is nothing to catch (the basket was not held, or everything seen has gone by)."""
        if ctx.result.get("basket") == "not held":
            return False
        while True:
            v = B.items.v
            cam_x = look["xy"][0] if look["xy"] is not None else LOOK_X
            if not at_look_pose():
                yield from to_look_pose(LOOK_Y0 if look["q"] is None else None)
            # ---------------- looks from above at whatever rides through the wrist camera's view (one a step)
            if at_look_pose():
                for tr in B.riders(min_obs=2):
                    have = tops.setdefault(tr.id, [])
                    n_whole = len(_whole(have))
                    if tr.id in B.passed or len(have) >= len(LOOK_AT) or n_whole >= N_TOP:
                        continue
                    xb = B.x_now(tr, ctx.t)
                    want_x = cam_x + LOOK_AT[len(have)]
                    if not (want_x <= xb <= cam_x + LOOK_SPAN[1] + 0.04):
                        continue
                    if tr.id == B.target and n_whole >= N_PLAN:
                        continue  # the hand is about to set off for it
                    t_img = ctx.t
                    wcam = ctx.wrist_cam(LEFT)
                    wrgb = ctx.rgb(calib.WRIST_NAMES[LEFT]).copy()
                    theirs = [np.asarray(o.pos_at(t_img, v, key="xy"), dtype=np.float64) for o in B.riders(min_obs=2) if o.id != tr.id and o.id not in B.passed]
                    view, info = yield from ctx.call(T.wrist_top_job, wcam, wrgb, wrist_self_mask(ctx, LEFT), tr.pos_at(t_img, v, key="base"),
                                                     tr.pos_at(t_img, v, key="xy"), B.item_prompts, 28.0, theirs, 60.0)
                    have.append(None if view is None else (view, t_img))
                    if view is not None:
                        B.confirmed.add(tr.id)
                    if view is not None and B.photo is not None and getattr(view, "desc", None) is not None:
                        info["top_sim"] = round(V.similarity(B.photo.desc, view.desc)["total"], 3)
                        info["head_sim"] = None if B.score(tr) is None else round(B.score(tr), 3)
                    ctx.note("L look from above" if view is not None else "L look from above: nothing", tr.id, {"x": round(xb, 3), **info})
                    break
            # ---------------- the target
            tr = B.track(B.target) if B.target is not None else None
            if tr is None or v is None or B.target in B.passed:
                if B.target is None and B.up.looks and getattr(B.up, "table", None) == [] and B.items.tracks:
                    return False  # everything seen has gone by and nothing is still coming up the belt: nothing to catch
                yield
                continue
            tid = tr.id
            x = B.x_now(tr, ctx.t)
            have = tops.get(tid, [])
            looked = len(have) >= len(LOOK_AT) or len(_whole(have)) >= N_PLAN
            if x < cam_x + LOOK_SPAN[1] and (not looked or x < cam_x + LOOK_SPAN[0]):
                yield  # still upstream, or its looks from above are still to come
                continue
            if B.basket_lift_k is None and ctx.result.get("basket") != "not held":  # the instruction's order: the basket is lifted first
                if x > X_LAST - 0.10:
                    ctx.note("L target rode past before the basket was up", tid)
                    B.passed.add(tid)
                    B.target = None
                    ctx.result["item"] = "passed"
                yield
                continue
            # ---------------- shape and catch
            dets = BS.pick_views(tr.dets, n=6)
            if len(dets) < 2:
                yield
                continue
            t_ref = ctx.t
            # only looks that show the whole thing go into the shape: one cut by the image edge carves nothing outside the image, and what
            # the head views alone leave there is a stretch along their lines of sight (held-out s100: three "shapes" of
            # 0.4 x 0.3 x 0.24 m, all from cut looks only), and a look that caught a part of the thing shrinks the shape to that part
            views = _whole(tops.get(tid, []))
            if not views and dets[-1].t - dets[0].t < 30:
                # no look from above and only a short stretch of head views (all from one side): the shape would be a guess along the
                # head camera's line of sight (held-out s101: such shapes lay 10-28 cm off and every grasp at them closed on nothing)
                if x > X_LAST - 0.14:
                    ctx.note("L no shape to go by", tid)
                    B.passed.add(tid)
                    B.target = None
                    ctx.result["item"] = "passed"
                yield
                continue
            ph, pinfo = None, {}
            if views:
                ph, pinfo = yield from ctx.call(PX.top_height, tops.get(tid, []), v.copy(), pool="cpu")
            est = yield from ctx.call(T.shape_job, ctx.head, dets, v.copy(), t_ref, views, None, pool="cpu")
            if ph is not None and est is not None and est.ok:
                est.info["ring_r_in"] = PX.inner_radius(pinfo.get("pts0"), v, t_ref, est.centre, ph)
                est.info["top_face_w"] = PX.top_face_width(pinfo.get("pts0"), v, t_ref, ph)
            expect = (tr.pos_at(t_ref, v, key="xy"), tr.pos_at(t_ref, v, key="base"))
            if views and not _sane(est, expect):
                # the looks from above and the head views do not meet in one place (held-out s100: twice the "shape" was what was left
                # outside the wrist image, 0.40 x 0.27 x 0.22 m and 13 cm from the thing): the head views alone, and the looks again
                ctx.note("L shape off with the looks from above", tid, _shape_note(est))
                tops[tid] = [None for h in tops.get(tid, []) if h is None or h[0].truncated]
                est = yield from ctx.call(T.shape_job, ctx.head, dets, v.copy(), t_ref, [], pool="cpu")
                views = []
            if not _sane(est, expect):
                ctx.note("L no shape", tid, _shape_note(est))
                if x > X_LAST - 0.14 or est is None or not est.ok:
                    B.passed.add(tid)
                    B.target = None
                else:
                    yield from ctx.steps(4)
                continue
            ctx.note("L shape", tid, {"centre": np.round(est.centre, 4).tolist(), "size": np.round(est.size, 4).tolist(), "yaw": round(float(np.degrees(est.yaw)), 1),
                                      "height": round(float(est.height), 4), "head_views": [d.t for d in dets], "top_views": [k for _, k in views]})
            if views:
                ctx.note("L parallax top", tid, {"top": None if ph is None else round(float(ph), 4), "hull": round(float(est.height), 4),
                                                 "n": pinfo.get("n"), "q50": pinfo.get("q50"), "why": pinfo.get("why"),
                                                 "ring_r_in": (est.info or {}).get("ring_r_in"), "top_face_w": (est.info or {}).get("top_face_w"),
                                                 "pairs": [{k: p_.get(k) for k in ("steps", "samples", "textured", "confident", "why")} for p_ in pinfo.get("pairs", [])]})
            if views and EA.wide(est):
                # a thing too wide for the hand on every side: two ears seen from above give the line across its head (ears module)
                ears, einfo = yield from ctx.call(EA.orient, views, v.copy(), t_ref, est)
                ctx.note("L ears", tid, einfo)
                if ears is not None:
                    if est.info is None:
                        est.info = {}
                    est.info["across_ears"] = ears
            min_t = (B.basket_lift_k + 2) if B.basket_lift_k is not None else None
            B.frozen.add(tid)
            others = []  # the other riders' places now: near foot, centre ray 2 cm up (a tall thing stands between the two)
            for o in B.riders(min_obs=2):
                if o.id != tid and o.id not in B.passed:
                    pb, pc = np.asarray(o.pos_at(t_ref, v, key="base"), dtype=np.float64), np.asarray(o.pos_at(t_ref, v, key="xy"), dtype=np.float64)
                    others += [pb, 0.5 * (pb + pc), pc]
            c = yield from ctx.call(_plan_catch, ctx.arms, est, v.copy(), t_ref, ctx.t, ctx.q.clone(), min_t, others, pool="cpu")
            if c is not None and c.ok and B.basket_up is not None and not str(c.info.get("stage", "")).startswith("across the ears"):
                ring_views = len(_whole(tops.get(tid, []))) >= 2
                wall_fit = (c.g.kind == "top" and BM.lowlean_like(est)
                            and min(est.size) > calib.OPEN_GAP - calib.FINGER_THICK)
                if wall_fit:
                    pad = c.tcp_ref + c.R[:, 0] * (calib.TIP - calib.PAD_H / 2)
                    # [src:model] 继承下段夹壁的偏心条件，只有原顶抓偏到边缘才量侧壁剖面。
                    wall_fit = np.linalg.norm(pad[:2] - est.centre) > .2 * min(est.size)
                if ring_views or wall_fit:
                    nearby = []
                    for rider in B.riders(min_obs=2):
                        if rider.id == tid or rider.id in B.passed:
                            continue
                        pb, pc = (np.asarray(rider.pos_at(t_ref, v, key=key)) for key in ("base", "xy"))
                        nearby.append((BS.pick_views(rider.dets, n=6), _whole(tops.get(rider.id, [])), [pb, .5*(pb+pc), pc]))
                    alternative = None
                    if ring_views:
                        from . import _pick_from_conveyor_by_image_inclined as inclined
                        alternative, details = yield from ctx.call(
                            inclined.candidate, ctx.arms, ctx.q.clone(), ctx.head, est, c, ctx.t, min_t,
                            nearby, dict(B.basket_up), MEETS[LEFT], tops[tid], pool="cpu")
                        if details is not None:
                            ctx.note("L measured inclined rim", dict(used=alternative is not None, **details))
                    if alternative is None and wall_fit:
                        from . import _pick_from_conveyor_by_image_wall_grip as wall
                        alternative, details = yield from ctx.call(
                            wall.candidate, ctx.arms, ctx.q.clone(), ctx.head, est, c, ctx.t, min_t,
                            nearby, dict(B.basket_up), MEETS[LEFT], pool="cpu")
                        if details is not None:
                            ctx.note("L measured lower wall", dict(used=alternative is not None, **details))
                    if alternative is not None:
                        c = alternative
            if c is None or not c.ok:
                st["no_catch"] += 1
                ctx.note("L no catch", tid, {"x": round(B.x_now(tr, ctx.t), 3)})
                B.frozen.discard(tid)
                if B.x_now(tr, ctx.t) > X_LAST - 0.14 or st["no_catch"] >= 4:
                    B.passed.add(tid)
                    B.target = None
                    ctx.result["item"] = "passed"
                    st["no_catch"] = 0
                else:
                    yield from ctx.steps(8)
                continue
            st["no_catch"] = 0
            tried = []
            held = False
            cols = [RT.column(est, t_ref)]  # the first try's free move to its start pose must not sweep through the thing itself
            while True:
                ctx.note("L catch", tid, c.info)
                why = yield from _catch(ctx, c, cols, v)
                cols = None
                if why is None:
                    held = True
                    break
                st["attempts"] += 1
                tried.append((c.g.pos[:2].tolist(), c.g.ang))
                c2 = None
                if st["attempts"] < MAX_TRIES:
                    c2, est2 = yield from _try_again(ctx, B, tid, est, v.copy(), t_ref, tried, why)
                if c2 is None:
                    p, R = ctx.arms.fk(LEFT, ctx.q[LEFT])
                    p = p.numpy().astype(np.float64)
                    yield from ctx.run({LEFT: Grip(ctx.tq[LEFT], 1.0, min_t=2, cap=6, ramp=0.25, what="open")})
                    up = Line(ctx.arms, LEFT, ctx.q[LEFT], p, p + np.array([0.0, 0.0, 0.08]), R, 1.0, v=0.015, cap=10, what="up")
                    if up.ok:
                        yield from ctx.run({LEFT: up})
                    break
                c, est = c2, est2
            B.frozen.discard(tid)
            if not held:
                ctx.result["item"] = "missed"
                B.passed.add(tid)  # it rides on out of reach
                B.target = None
                continue
            ctx.note("L item held", round(float(ctx.grip[LEFT]), 3))
            ctx.result["item"] = "held"
            B.watching = False  # nothing to look for on the belt while the thing is carried over
            ok = yield from drop_in_basket(ctx, B, c, est)
            ctx.result["item"] = "dropped" if ok else "drop failed"
            st["attempts"] += 1
            B.passed.add(tid)  # it has left the belt either way
            B.target = None
            if ok:  # the left hand is just over the basket's free half: look down into it
                seen = yield from DN.look_in(ctx, B)
            else:
                seen = {"found": False, "why": "not let go over the basket"}
            B.dropped = {"tid": tid, "t": ctx.t, "look": seen, "match": DN.match_of(B, B.track(tid))}
            B.watching = True
            return True

    def check(ctx):
        return DN.check(ctx, B, HELD_BAR, PV.WAIT)

    def home(ctx):  # only the left hand: the right one keeps the basket up (the instruction's first part)
        yield from SK.go_home(ctx, (LEFT,))

    yield from SK.work_until_done(ctx, check, work, home=home, arms=(LEFT,))


def _whole(looks):
    """Of a thing's looks from above [(View, step) or None], those that show all of it: not cut by the image edge, and not just a part
    of it (a mask much smaller than the thing's largest one)."""
    w = [x for x in looks if x is not None and not x[0].truncated]
    if len(w) >= 2:
        a = [int(np.asarray(x[0].mask).sum()) for x in w]
        w = [x for x, a_ in zip(w, a) if a_ >= PART * max(a)]
    return w




def _shape_note(est):
    if est is None:
        return None
    return {"centre": np.round(est.centre, 3).tolist(), "size": np.round(est.size, 3).tolist(), "height": round(float(est.height), 3), "n": int(len(est.points))}


def _sane(est, expect):
    """Whether a shape can be the tracked thing's: it lies where the head track puts the thing (expect: its centre ray's and its near
    foot's place on the belt) and is no bigger than anything this hand could take."""
    if est is None or not est.ok:
        return False
    c = np.asarray(est.centre, dtype=np.float64)[:2]
    off = min(float(np.hypot(*(c - np.asarray(e, dtype=np.float64)[:2]))) for e in expect)
    return off <= SANE_OFF and float(max(est.size)) <= SANE_SIZE and float(est.height) <= SANE_HEIGHT


def _try_again(ctx, B, tid, est, v, t_ref, tried, why):
    """After a catch that came up empty (closed on nothing, the thing slipped out in the first centimetres of the lift, or the hand
    came down on it) and while the thing still rides in reach: open and rise a little, look with the wrist camera where the thing is
    now (the failed grasp may have pushed it), and plan a quick second catch at the earliest place down the belt, with another grasp
    where there is one. -> (Catch, Estimate it was planned on) or (None, None)."""
    import dataclasses

    from ..skills import wrist_self_mask

    x_thing = float(est.centre[0] + v[0] * (ctx.t - t_ref))
    x_end = X_LAST + (AGAIN_MORE if float(est.centre[1]) >= AGAIN_Y else 0.0)
    if x_thing + 0.12 > x_end:
        ctx.note("L no room for a second try", tid, {"x": round(x_thing, 3)})
        return None, None
    p, R = ctx.arms.fk(LEFT, ctx.q[LEFT])
    p = p.numpy().astype(np.float64)
    dz = float(np.clip(est.top + 0.08 - p[2], 0.03, 0.09))
    up = Line(ctx.arms, LEFT, ctx.q[LEFT], p, p + np.array([0.0, 0.0, dz]), R, 1.0, v=0.02, cap=6, what="up_open")
    if up.ok:
        yield from ctx.run({LEFT: up})
    else:
        yield from ctx.run({LEFT: Grip(ctx.tq[LEFT], 1.0, min_t=2, cap=4, ramp=0.3, what="open")})
    t_img = ctx.t
    xy = np.asarray(est.centre, dtype=np.float64)[:2] + v * (t_img - t_ref)
    theirs = [np.asarray(o.pos_at(t_img, v, key="xy"), dtype=np.float64) for o in B.riders(min_obs=2) if o.id != tid and o.id not in B.passed]
    found, info = yield from ctx.call(T.wrist_find_job, ctx.wrist_cam(LEFT), ctx.rgb(calib.WRIST_NAMES[LEFT]).copy(), wrist_self_mask(ctx, LEFT),
                                      xy, float(est.height), B.item_prompts, theirs)
    est2, moved = est, None
    if found is not None:
        d = np.asarray(found, dtype=np.float64) - xy
        moved = float(np.hypot(*d))
        if FOUND_MOVED[0] <= moved <= FOUND_MOVED[1] and not info.get("cut"):
            est2 = dataclasses.replace(est, points=est.points + np.array([d[0], d[1], 0.0]), centre=(float(est.centre[0] + d[0]), float(est.centre[1] + d[1])))
            if (est.info or {}).get("across_ears") is not None:
                # pushed by the failed grasp: it may have turned as well, so the line across its ears is no longer known
                est2.info = {k: val for k, val in est.info.items() if k != "across_ears"}
    ctx.note("L after the failed catch", tid, {"why": why, "moved": None if moved is None else round(moved, 3), "shifted": est2 is not est,
                                             **{k: info[k] for k in ("px", "why", "found_xy", "cut", "dist", "wide", "n_cands") if k in info}})
    x_thing = float(est2.centre[0] + v[0] * (ctx.t - t_ref))
    first = math.ceil((x_thing + 0.112) / AGAIN_STEP) * AGAIN_STEP
    meets = tuple(round(float(m), 3) for m in np.arange(first, x_end + 1e-6, AGAIN_STEP))
    if not meets:
        return None, None
    back = v * (t_img - t_ref)  # (the planner works in the frame of step t_ref)
    c2 = yield from ctx.call(_plan_catch, ctx.arms, est2, v.copy(), t_ref, ctx.t, ctx.q.clone(), None, [o - back for o in theirs], {LEFT: meets}, True, tuple(tried), pool="cpu")
    if c2 is None or not c2.ok or c2.x_meet > x_end + 1e-6:
        ctx.note("L no second catch", tid, {"x": round(x_thing, 3), "meets": list(meets)})
        return None, None
    return c2, est2


def _plan_catch(arms, est, v, t_ref, t_now, q_now, min_t, others=(), meets=None, quick=False, avoid=()):
    original = _fixed_wrist_catch(arms, est, v, t_ref, t_now, q_now, min_t, others, meets, quick, avoid)
    if quick or original is None or original.g.kind != "top" or not SL.low(est):
        return original
    # [src:model] 保留已直立的原抓；只在能用更直的接触角时才搜索离带后转腕方案。
    if abs(original.tilt) <= 1e-6:
        return original
    from .. import grasp as G
    from . import _pick_from_conveyor_by_image_pivot as pivot
    pool = [g for g in G.candidates(est, side=False) if g.kind == "top"]
    if original.info.get("clear_of_neighbours"):
        pool = SL.clear_of(pool, others)
    return pivot.plan(arms, original, est, v, t_ref, t_now, q_now, min_t, (MEETS if meets is None else meets)[LEFT], pool)


def _fixed_wrist_catch(arms, est, v, t_ref, t_now, q_now, min_t, others=(), meets=None, quick=False, avoid=()):
    """The staged planning below; a low thing that it would take from above with a leaning hand (or for which it finds nothing) is
    first tried with the hand upright along a slanted line (the slant module: upright hands hold low things far more often, and
    the slanted way in and lift is what puts an upright catch in the arm's reach from the belt's middle outwards)."""
    c = _plan_catch_staged(arms, est, v, t_ref, t_now, q_now, min_t, others, meets, quick, avoid)
    if quick or not SL.low(est):
        return c
    if c is not None and c.ok and (c.g.side or c.g.kind != "top" or abs(float(c.tilt)) < math.radians(5.0)):  # [src:hand-set] upright already
        return c
    from .. import grasp as G

    tops = [g for g in G.candidates(est, side=True) if not g.side]
    free = SL.clear_of(tops, others)
    for pool in ((free, tops) if 0 < len(free) < len(tops) else (tops,)):
        c2 = SL.plan_slant(arms, LEFT, est, v, t_ref, t_now, q_now, (MEETS if meets is None else meets)[LEFT], pool, min_t)
        if c2 is not None and c2.ok:
            c2.info["clear_of_neighbours"] = len(pool) == len(free)
            c2.info["stage"] = "upright, slanted"
            return c2
    return c


def _plan_catch_staged(arms, est, v, t_ref, t_now, q_now, min_t, others=(), meets=None, quick=False, avoid=()):
    """按实测物形、手指开口、邻近物位置与机械臂可达性交替尝试抓法。"""
    from .. import grasp as G

    plain = list(G.candidates(est, side=True))
    lowlean = BM.lowlean_cands(est) if BM.lowlean_like(est) else []
    rim = _rim_cands(est) if BM.rim_like(est) else []

    def clear(cands):
        free = []
        for g in cands:
            ang = g.ang + (np.pi / 2 if g.side else 0.0)  # the closing axis' heading (a side grasp's `ang` is its approach)
            u = np.array([np.cos(ang), np.sin(ang)])
            w = np.array([-u[1], u[0]])
            if not any(abs(float((np.asarray(o)[:2] - g.pos[:2]) @ u)) < 0.13 and abs(float((np.asarray(o)[:2] - g.pos[:2]) @ w)) < 0.07 for o in others):
                free.append(g)
        return free

    low = tuple(np.radians(d) for d in (0.0, 25.0, -25.0))
    ctr = np.asarray(est.centre, dtype=np.float64)[:2]
    spans = any((not g.side) and float(np.hypot(*(np.asarray(g.pos, dtype=np.float64)[:2] - ctr))) <= SPAN_OFF for g in plain)
    tfw = (est.info or {}).get("top_face_w")
    if spans and tfw is not None and tfw > calib.OPEN_GAP - TOP_FACE_MARGIN:
        # 当前测得的顶部截面超过开指间距，顶抓到的截面无法包住物体中心。
        spans = False
    if spans and float(min(est.size)) > WIDE:
        lowlean = []
    ordinary = (("plain, upright", plain, low), ("any lean / low pinch", plain + lowlean, None))
    mild = []
    for grasp in rim:
        if not grasp.tilts:
            continue
        shallow = copy.copy(grasp)
        least = min(abs(angle) for angle in grasp.tilts)
        shallow.tilts = tuple(angle for angle in grasp.tilts if abs(angle) == least)
        mild.append(shallow)
    edges = (("rim pinch, shallowest available", mild, None), ("rim pinch", rim, None))
    if rim and not spans:
        stages = edges + ordinary
    elif lowlean and not spans:
        stages = (("low pinch", lowlean, None),) + ordinary + edges
    else:
        stages = ordinary + edges
    ears = (est.info or {}).get("across_ears")
    if ears is not None:
        across = EA.cands(est, ears)  # across the head, between the ears, first (ears module); the other grasps if none of these is in reach
        if across:
            stages = (("across the ears", across, low), ("across the ears, any lean", across, None)) + tuple(stages)
    meets = MEETS if meets is None else meets
    for only_clear in (True, False):
        for name, cands, tilts in stages:
            pool = clear(cands) if only_clear else cands
            if not pool or (not only_clear and len(pool) == len(clear(cands))):
                continue  # (nothing to try, or the same grasps as in the first round)
            n_c = max(6, len(pool)) if name.startswith("across the ears") else 6  # (every grasp across the ears: they differ in heading)
            c = BM.plan_catch(arms, est, v, t_ref, t_now, q_now, arms_order=(LEFT,), meets=meets, cands=pool, min_t=min_t, tilts=tilts, quick=quick, avoid=avoid,
                              n_cands=n_c)
            if c is not None and c.ok:
                c.info["clear_of_neighbours"] = only_clear
                c.info["stage"] = name
                c.info["spans"] = bool(spans)
                return c
    # 常规候选不可达时，再在整个候选池中寻找可达姿态。
    wide = plain + lowlean
    free = clear(wide)
    for pool in ((free, wide) if 0 < len(free) < len(wide) else (wide,)):
        if not pool:
            continue
        c = BM.plan_catch(arms, est, v, t_ref, t_now, q_now, arms_order=(LEFT,), meets=meets, cands=pool, min_t=min_t, tilts=None, quick=quick, avoid=avoid,
                          n_cands=WIDE_N, n_try=WIDE_TRY)
        if c is not None and c.ok:
            c.info["clear_of_neighbours"] = len(pool) == len(free)
            c.info["stage"] = "whole pool"
            c.info["spans"] = bool(spans)
            return c
    return None


TOP_FACE_MARGIN = 0.004  # [src:hand-set] m under the full opening: a top face this wide or wider cannot be spanned
RING_MIN = 0.25  # [src:hand-set] a hole / inner wall this share of the rim radius or more in: the wall's thickness is measured
THICK = 0.015  # [src:common-sense] m: a wall at least this thick (a ring's round tube, not a cup's wall) is pinched at half its height


def _rim_cands(est):
    """Rim pinches (one finger inside, one outside) placed by the measured wall (p_belt cand2): the inner radius of the top face from
    the parallax samples (est.info["ring_r_in"]) and the rim circle give the wall's thickness; the pinch closes on the wall's middle and
    opens so far that the inner finger comes down over the middle of the hole, i.e. both fingers meet the wall together. The library's
    pinch assumes a cup's 8 mm wall: on a 96 mm ring with a ~3.4 cm tube its inner finger came down near the hole's far edge, met the
    inner wall first and shoved the ring outwards before the outer finger arrived (development truth: the ring is the most lost
    thing, 36 of 73 first catches; displaced during the descent or the closing in most of them). Without a measured hole: the library's."""
    from .. import grasp as G
    from ..objects import rim_circle

    r_in = (est.info or {}).get("ring_r_in")
    if r_in is None:
        return BM.rim_cands(est)
    c, r_out = rim_circle(est)
    if r_out < 0.02 or r_in < RING_MIN * r_out or r_in > r_out - 0.004:
        return BM.rim_cands(est)
    wall = r_out - r_in
    depth = 0.5 * float(est.height) if wall >= THICK else min(0.018, 0.6 * float(est.height))  # [src:common-sense] a round tube is widest at half its height
    rim = G.rim_grasps(est, depth=depth, wall=wall)
    r_mid = r_out - 0.5 * wall
    for g in rim:
        g.cost += BM.RIM_COST
        g.half = max(0.01, min(0.5 * calib.OPEN_GAP, r_mid) - BM.OPEN_EXTRA)  # the inner finger opens over the hole's middle
        g.info.update(ring_r_in=round(float(r_in), 4), wall=round(float(wall), 4))
    return rim


def _catch(ctx, c, cols=None, v=None):
    """Play a belt_move Catch with the left hand: joint move to its start pose, wait for the belt, then the time-indexed path (down along
    the approach while riding along, close, lift). -> None when something is held after the lift, else why not ('blocked': the hand
    stayed above its path on the way down, i.e. it sits on the thing; 'empty': the closed fingers read empty; 'slipped')."""
    st = {"high": 0, "closed": None}
    # the free move to the start pose: straight in joint space unless that would sweep the hand through one of the things in
    # cols (their measured columns riding the belt; see the route module) - then over them, if there is such a way in time
    move = None
    if cols and v is not None and c.g.side:  # (the hand turns from pointing down to pointing across the belt on this move)
        move, how = RT.start_route(ctx.arms, LEFT, ctx.q[LEFT].clone(), c, cols, np.asarray(v, dtype=np.float64), ctx.t, ctx.q[RIGHT].clone())
        if how is not None:
            ctx.note("L way to the start pose", how)
    if move is None:
        move = JointMove(c.q_start, c.open_cmd, v=BM.V_MOVE, tol=0.02, cap=max(10, c.t_start - ctx.t - 1), what="to_start")
    yield from ctx.run({LEFT: move})
    while ctx.t < c.t_start - BM.LEAD:
        yield
    ctx.mem[f"phase{LEFT}"] = "in"

    def check():
        t = ctx.t
        if c.t_hover + c.n_hover + 4 <= t <= c.t_g:
            pa, _ = ctx.arms.fk(LEFT, ctx.q[LEFT])
            dz = float(pa[2]) - float(c.pose_at(t - BM.LEAD)[2])
            st["high"] = st["high"] + 1 if dz > BLOCKED else 0
            if st["high"] >= 3:
                ctx.note("L catch: blocked on the way down", round(dz, 3))
                return "blocked"
        if t == c.t_g:
            _note_reach(ctx, LEFT, c.pose_at(t - BM.LEAD), "L at item")
        if st["closed"] is None and t >= c.t_close + 1:
            st["closed"] = float(ctx.grip[LEFT])
            ctx.note("L catch: closed", round(st["closed"], 4))
            if st["closed"] < HELD_ITEM:
                return "empty"
        elif st["closed"] is not None and t >= c.t_close + 3 and float(ctx.grip[LEFT]) < HELD_ITEM:
            # the first centimetres of the lift are the test: the fingers read empty = it stayed on the belt (the hand stops here,
            # low and still over it, instead of finishing the lift)
            pa, _ = ctx.arms.fk(LEFT, ctx.q[LEFT])
            ctx.note("L catch: slipped out while lifting", {"up": round(float(pa[2]) - float(c.grasp_at(t)[2]), 3), "k": t - c.t_close})
            return "slipped"
        return None

    why = yield from ctx.run({LEFT: BM.Follow(ctx, c)}, "catch", until=check)
    ctx.mem[f"phase{LEFT}"] = "lift"
    if why:
        return why
    if float(ctx.grip[LEFT]) < HELD_ITEM:
        ctx.note("L catch: slipped out while lifting", round(float(ctx.grip[LEFT]), 4))
        return "slipped"
    return None


def drop_in_basket(ctx, B, c, est):
    """Rise straight up, wait for the basket to be up, go over its free half and let go with the thing's lowest point a little above the
    rim."""
    R = np.asarray(c.R, dtype=np.float64)
    P_rel = np.asarray(est.points, dtype=np.float64) - np.asarray(c.tcp_ref, dtype=np.float64)  # the thing's points relative to the TCP at the grasp (world axes)
    if hasattr(c, "pivot_air"):
        _, carried_R = c.pivot_pose(c.t_end)
        P_rel = P_rel @ (carried_R @ R.T).T
        R = carried_R
    p_now, _ = ctx.arms.fk(LEFT, ctx.q[LEFT])
    p_now = p_now.numpy().astype(np.float64)
    while B.basket_up is None:
        if ctx.result.get("basket") == "not held":
            return False
        yield
    bu = B.basket_up
    rim_z = bu["rim_z"]
    while ctx.t < bu["t"] + 6:  # let it stop swinging
        yield
    presented = False
    if c.info.get("previous_grasp_kind",c.g.kind) == "rim":
        openings = tuple(0.5 * calib.gap_of_reading(float(read)) for read in ctx.grip)
        plan = yield from ctx.call(PR.make_plan, ctx.arms, ctx.q.clone(), c, est, dict(bu), openings, pool="cpu")
        if plan is not None:
            motion, basket_motion, tcp_d, R_d, details = plan
            ctx.note("L drop plan", {"free": np.round(bu["free"], 3).tolist(), "room": np.round(bu["room"], 3).tolist(), "present": details})
            before = np.asarray(bu["H"]).copy()
            request = {"move": basket_motion, "done": False, "cancel": False}
            if details["both"]:
                B.present_request = request
            lost = lambda: "lost" if float(ctx.grip[LEFT]) <= HELD_ITEM else None
            why = yield from ctx.run({LEFT: motion}, "present_object", until=lost)
            if why:
                request["cancel"] = True
            elif not details["both"]:
                B.present_request = request
            while not request["done"] and (not why or details["both"]):
                if lost():
                    why = "lost"
                    request["cancel"] = True
                yield
            if why:
                ctx.note("L item slipped on the way", round(float(ctx.grip[LEFT]), 3), {"at": "present"})
                return False
            if ctx.result.get("basket") == "not held":
                return False
            while ctx.t < bu["t"] + 6:  # [src:common-sense] 沿用抬篮后消摆的等待
                yield
            if lost():
                ctx.note("L item slipped on the way", round(float(ctx.grip[LEFT]), 3), {"at": "presented basket"})
                return False
            hand, rot = ctx.arms.fk(LEFT, ctx.q[LEFT])
            shift = np.asarray(bu["H"]) - before
            expected = tcp_d + np.r_[shift[:2] - np.asarray(details["shift"]), shift[2]]
            # 校验实际停位；若任一手提前停下，依据现在的篮位重新排放置。
            presented = np.linalg.norm(hand.numpy() - expected) <= PR.PAD and np.linalg.norm(rot.numpy() - R_d) <= PR.ROT_TOL
            if not presented:
                p_now = hand.numpy().astype(float)
                # 后续的包围点从握持时的世界系转入当前手腕的世界系。
                P_rel = P_rel @ (rot.numpy() @ R.T).T
                R = rot.numpy().astype(float)
            rim_z = bu["rim_z"]
    if not presented:
        plan_d = M.plan_drop(ctx.arms, ctx.q[LEFT].clone(), R, P_rel, bu["free"], rim_z, axis=bu["d"][:2], room=bu["room"])
        if plan_d is None:
            ctx.note("L no drop pose")
            return False
        tcp_d, R_d, q_d, info_d = plan_d
        ctx.note("L drop plan", {"free": np.round(bu["free"], 3).tolist(), "room": np.round(bu["room"], 3).tolist(), **info_d})
        # straight up, straight across at that height, straight down, the hand's rotation as it grasped the whole way where it can be
        # (a joint-space move swings and turns the hand on its way: held-out s101, 5 of 9 held things were shaken out before the basket)
        z_safe = max(p_now[2], tcp_d[2] + 0.04)
        Rt = torch.as_tensor(R, dtype=torch.float32)
        Rd = torch.as_tensor(R_d, dtype=torch.float32)
        same = float(np.abs(np.asarray(R_d) - R).max()) < 1e-3
        lost = lambda: "lost" if float(ctx.grip[LEFT]) <= HELD_ITEM else None  # noqa: E731
        over = np.array([tcp_d[0], tcp_d[1], z_safe])
        legs = [("rise", p_now, np.array([p_now[0], p_now[1], z_safe]), Rt, 0.012)]
        if same:
            legs += [("across", legs[0][2], over, Rt, 0.010), ("lower", over, tcp_d, Rt, 0.008)]
        why, at = None, p_now
        for name, a, b_, Rl, vel in legs:
            m = Line(ctx.arms, LEFT, ctx.q[LEFT], a, b_, Rl, 0.0, v=vel, what=name)
            if not m.ok:
                same = False  # the straight way is not reachable all along: the joint move below
                break
            why = yield from ctx.run({LEFT: m}, name, until=lost)
            at = b_
            if why:
                break
        if not why and not same:
            q_a, ok = ctx.arms.solve(LEFT, tuple(over), Rd, q_d, seeds=12)
            goal = q_a if ok else q_d
            half = tuple(0.5*calib.gap_of_reading(float(g)) for g in ctx.grip)
            path = yield from ctx.call(CP.detour,ctx.arms,ctx.q.clone(),goal,est,c,dict(bu),half,pool="cpu")
            if path is not None:
                away,prior,R_b,details = path
                if not (yield from CP.request(ctx,B,away)):
                    return False
                actual,_ = ctx.arms.fk(RIGHT,ctx.q[RIGHT])
                if np.linalg.norm(actual.numpy()-prior-np.asarray(details["shift"]))>calib.TIP:
                    ctx.note("R basket did not reach clear path")
                    return False
                ctx.note("L basket moved clear",details)
            why = yield from ctx.run({LEFT: JointMove(goal, 0.0, v=0.05, tol=0.02, cap=90, what="over_basket")}, "over_basket", until=lost)
            if path is not None:
                actual,_ = ctx.arms.fk(RIGHT,ctx.q[RIGHT])
                back = Line(ctx.arms,RIGHT,ctx.q[RIGHT],actual.numpy(),prior,R_b,0.0,v=.012)
                if not back.ok or not (yield from CP.request(ctx,B,back)):
                    return False
                actual,_ = ctx.arms.fk(RIGHT,ctx.q[RIGHT])
                if np.linalg.norm(actual.numpy()-prior)>calib.TIP:
                    ctx.note("R basket did not return to opening")
                    return False
                ctx.note("R basket clear path restored")
                yield from ctx.steps(6)

            if not why and ok:
                down = Line(ctx.arms, LEFT, ctx.q[LEFT], over, tcp_d, Rd, 0.0, v=0.008, what="lower")
                why = yield from ctx.run({LEFT: down if down.ok else JointMove(q_d, 0.0, v=0.04, cap=30)}, "lower", until=lost)
        if why or float(ctx.grip[LEFT]) <= HELD_ITEM:
            ctx.note("L item slipped on the way", round(float(ctx.grip[LEFT]), 3), {"at": np.round(at, 3).tolist()})
            return False
    ctx.note("L release", {"tcp": np.round(tcp_d, 3).tolist(), "rim_z": round(rim_z, 3)})
    yield from ctx.run({LEFT: Grip(ctx.tq[LEFT], 1.0, min_t=6, cap=14, ramp=0.5, what="open")})
    B.dropped_t = ctx.t
    p_now, _ = ctx.arms.fk(LEFT, ctx.q[LEFT])
    p_now = p_now.numpy().astype(np.float64)
    up = Line(ctx.arms, LEFT, ctx.q[LEFT], p_now, p_now + np.array([0.0, 0.0, 0.06]), torch.as_tensor(R_d, dtype=torch.float32), 1.0, v=0.012, what="up")
    if up.ok:
        yield from ctx.run({LEFT: up})
    return True
