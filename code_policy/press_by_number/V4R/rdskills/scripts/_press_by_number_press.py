"""Pressing push buttons an exact number of times, each press confirmed by proprioception (helpers of scripts/press_by_number.py;
requested for the library as a general press skill, see requests/press_by_number.md).

Nothing about the button is known in advance except where vision puts it (table xy, a rough top height). How deep a press must go
is found by contact, and every press is force-limited (like the official demonstrations, whose fingertips go down to the cap's bottom
and straight back up): near the cap the hand is only ever sent LEAD (3 mm) below where it is measured (forward kinematics of the joint
readings), so it presses with a bounded force and comes to rest by itself when the cap bottoms out. The first press on a button goes
down this way from above the seen top and keeps the height where the hand came to rest (the stop); later presses go fast to just
above the stop, press the same bounded way, and come back up until the fingertips have been clear of the rest top for a few steps
(the spring needs a moment to bring the cap back, and the next press only counts from a released button).
A press is counted when the hand came to rest on the cap's bottom or went on deeper (the cap can be pushed ~1 cm below its usual
bottom; with the force-limited press the cap also goes down before closed fingers wedged apart by it slide off); one that stayed
above the bottom is not counted, and a press with the fingers pushed apart or the hand pushed sideways makes the next one find the
stop again slowly. After every press the hand rises until it is RELEASE above the cap's real bottom (the highest bottom a clean press found,
not a deeper one) and stays there a few steps: the cap follows the finger up with a lag, and the next press only counts from a cap
that has sprung back all the way: a press only begins from a fully released button. (The rules were set on held-out layouts in
development; when deployed they read only the arm's joints.)
Hand straight down, fingers closed, closing axis along y (two hands can work ~12 cm apart), the seam between the fingertips over the
cap centre. (Pressing with one fingertip of the open hand put the push 5 cm off the wrist: the hand tipped; one closed fingertip
centred on the cap got pushed apart more often than the seam centred.)
The two-arm job order (one job pressing at a time, the next hand waiting over its button, an idle hand making way) is adapted from an
earlier mesh-based expert's scheduler.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os

import numpy as np
import torch

from .. import calib
from ..kin import hand_rot
from ..motion import JointMove, Line, Path, safe_joint_move

TZ = calib.TABLE_Z
TIP = calib.TIP


def _env(name, default):
    return float(default)  # (was an environment switch; never set in any run)


LEAD = _env("PBN_LEAD", 0.003)  # force-limited pressing: the hand is sent this far below where it is measured, never further
STILL = _env("PBN_STILL", 0.0006)  # measured descent below this per step (two steps): the cap has bottomed out
APPROACH = _env("PBN_APPROACH", 0.007)  # quick presses go fast to this far above the stop, then force-limited
FLOOR = _env("PBN_FLOOR", 0.012)  # quick presses are never sent lower than this below the stop
SLIP = _env("PBN_SLIP", 0.004)  # measured fingertips this far below the stop: the hand slid past it
DXY_MAX = _env("PBN_DXY_MAX", 0.007)  # the hand pushed this far sideways off the aim while pressing: the stop is not trusted
PRESS_CAP = int(_env("PBN_PRESS_CAP", 40))  # control steps of force-limited pressing at most (a slow first press from 2 cm too high
# a seen top took more than 24: held-out s112 layout 6)
LEAD_FAR = _env("PBN_LEAD_FAR", 0.006)  # ... sent this far below while the hand is still FAR_ABOVE over the seen top (nothing to touch yet)
FAR_ABOVE = _env("PBN_FAR_ABOVE", 0.008)
V_DOWN = _env("PBN_V_DOWN", 0.009)  # m per step, quick approach of later presses
V_UP = _env("PBN_V_UP", 0.009)
V_LINE = _env("PBN_V_LINE", 0.014)  # m per step, between buttons
V_JOINT = _env("PBN_V_JOINT", 0.13)  # rad per step
SEEK_FROM = _env("PBN_SEEK_FROM", 0.028)  # fingertips this far above the seen top before the first press
SEEK_BELOW = _env("PBN_SEEK_BELOW", 0.04)  # ... and at most this far below it (the seen top can be 1.7 cm too high: monocular depth)
CONFIRM = _env("PBN_CONFIRM", 0.0015)  # measured fingertips within this of the stop: the press is made
CLEAR = _env("PBN_CLEAR", 0.009)  # before any stop is known: fingertips this far above the seen top count as released
RELEASE = _env("PBN_RELEASE", 0.025)  # fingertips this far above the cap's real bottom: released (its rest top is ~5 mm above it)
HOVER = _env("PBN_HOVER", 0.005)  # the hover between presses is this much above the release height
HIGH = _env("PBN_HIGH", 0.06)
OPEN = _env("PBN_OPEN", 0.0)  # gripper command while pressing (0 = closed)
PAD_OUT = _env("PBN_PAD_OUT", 0.0)  # with the hand open: the pressing fingertip's centre this far outward of the cap centre
CLOSED_OFFSET = bool(int(_env("PBN_CLOSED_OFFSET", 0)))  # closed fingers: 1 = one fingertip over the cap centre (held-out: the fingers
# were pushed apart MORE often, s110/s112 5 of ~60 first presses), 0 = the seam between them over the centre (2 of 30)
PRIED = _env("PBN_PRIED", 0.06)  # gripper reading this far from what it was when the press began: the fingers are being pushed
# apart (normal presses: 0.00-0.04); the stop learned then is not trusted
DWELL = int(_env("PBN_DWELL", 3))
HOLD_MIN = int(_env("PBN_HOLD_MIN", 2))
HOLD_CAP = int(_env("PBN_HOLD_CAP", 10))
HIGH_MAX = _env("PBN_HIGH_MAX", 0.016)  # a quick press that comes to rest up to this far above the stop is counted, and the stop raised
# (a first slow press sometimes ends 0.7-1.4 cm below the cap's real bottom; the quick presses after it rest on the real bottom and
# registered: simulator truth, held-out s110 layout 9)
BOUNCE = _env("PBN_BOUNCE", 0.003)  # came to rest more than this above its lowest point: bounced, the rest height is not a stop
DROP_MIN = _env("PBN_DROP_MIN", 0.006)  # a slow press must go down at least this far before it may come to rest ...
ABOVE_TOP = _env("PBN_ABOVE_TOP", 0.008)  # no press may come to rest higher than this above the seen top: the cap's bottom is below its top,
# and the monocular top is at most ~7 mm too low (held-out: seen 0.789, bottom 0.791); something else held the hand there (held-out
# s112 layout 9: rests rising 0.809 -> 0.844 on a disturbed button, counted while the scorer saw none)
DWELL_CAP = int(_env("PBN_DWELL_CAP", 10))
RETRIES = int(_env("PBN_RETRIES", 3))


@dataclass
class Button:
    """A push button as the policy knows it: from vision (xy, top), and from contact once pressed (stop, touch)."""

    idx: int
    xy: np.ndarray
    top: float  # seen top (absolute z), coarse
    colour: str
    score: float = 0.0
    stop: float | None = None  # fingertip z where the cap bottoms out (median of the heights where the hand was held up)
    touch: float | None = None  # fingertip z where the cap first pushed back
    presses: int = 0
    held: list = field(default_factory=list)  # fingertip heights where the hand was held up, one per press
    soft: bool = False  # the stop is not trusted (fingers pushed apart / hand pushed sideways while it was found): find it again
    log: list = field(default_factory=list)

    def bottom_hi(self):
        """The cap's real bottom: the highest height a clean press came to rest at (a press sometimes pushes the cap ~1 cm deeper)."""
        return max(self.held) if self.held else self.stop

    def clear_z(self):
        """Fingertip height at which the cap is surely released: well above its real bottom (the cap follows the finger up with a lag;
        after a press that went deep, a release height computed from that deeper stop left the cap below 0.95 and the next press did
        not register: simulator truth, held-out s110 layout 9)."""
        if self.stop is None:
            return self.top + CLEAR
        return max(self.bottom_hi() + RELEASE, self.top - 0.005)

    def hover_z(self):
        return (self.top + SEEK_FROM) if self.stop is None else self.clear_z() + HOVER


# ---------------------------------------------------------------------------------------------------------------- the hand

def hand_yaw(arms, arm):
    """Closing axis along y, turned so that the wrist camera sits on the arm's outer side (left arm: -x, right arm: +x)."""
    c = arms.cam_in_tcp[arm][:3, 3]
    best = None
    for yaw in (math.pi / 2, -math.pi / 2):
        R = hand_rot(yaw).numpy()
        off = float((R @ c)[0])
        key = off if arm == 1 else -off
        if best is None or key > best[0]:
            best = (key, yaw)
    return best[1]


def aim(btn, R, grip=None):
    """TCP xy that puts the centre of one fingertip (the one on the far side, +y) over the cap centre, the hand on the robot's side (-y)
    of it: with the fingers closed the TCP is half a finger thickness nearer the robot than the cap centre."""
    g = OPEN if grip is None else grip
    if g < 0.5 and not CLOSED_OFFSET:
        return np.asarray(btn.xy, dtype=np.float64)
    u = np.asarray(R.numpy() if hasattr(R, "numpy") else R, dtype=np.float64)[:, 1][:2]
    s = 1.0 if u[1] >= 0 else -1.0
    off = 0.5 * calib.OPEN_GAP * g + 0.5 * calib.FINGER_THICK - (PAD_OUT if g >= 0.5 else 0.0)
    return np.asarray(btn.xy, dtype=np.float64) - s * off * u


def tcp(ctx, arm, q=None):
    p, R = ctx.arms.fk(arm, ctx.q[arm] if q is None else q)
    return p.numpy().astype(np.float64), R


def tip_z(ctx, arm, q=None):
    """Fingertip height of a hand straight down: TCP z - TIP (measured joints by default)."""
    return float(tcp(ctx, arm, q)[0][2]) - TIP


def rise_to(ctx, arm, z_tip, v=V_LINE):
    """Straight up until the fingertips are at z_tip (nothing below is touched; a joint move from low beside a button can press it)."""
    p, R = tcp(ctx, arm)
    if p[2] - TIP >= z_tip - 0.003:
        return
    m = Line(ctx.arms, arm, ctx.q[arm], p, np.array([p[0], p[1], z_tip + TIP]), R, float(ctx.tg[arm]), v=v, lim=0.08, cap=30, what="rise")
    yield from ctx.run({arm: m}, "rise")


def _path(ctx, arm, p0, p1, R, v, v_end=None, end_len=0.0):
    m = Line(ctx.arms, arm, ctx.q[arm], p0, p1, R, OPEN, v=v, v_end=v_end, end_len=end_len, lim=0.08)
    return m.traj, m.ok


def goto(ctx, arm, btn, R, z_high, obstacles=None, near=False):
    """Hand straight down over the button at its hover height: from over another button (near), rise / across / down in straight lines;
    from anywhere else, a checked joint move to above it, then straight down. -> True when there."""
    arms = ctx.arms
    p, R_now = tcp(ctx, arm)
    xy = aim(btn, R)
    above = np.array([xy[0], xy[1], z_high + TIP])
    hover = np.array([xy[0], xy[1], btn.hover_z() + TIP])
    moved = False
    if near:
        yield from rise_to(ctx, arm, z_high)
        p, R_now = tcp(ctx, arm)
        m = Line(arms, arm, ctx.q[arm], p, above, R_now, OPEN, v=V_LINE, R1=R, lim=0.08, cap=60, what="across")
        n_fair = float(np.linalg.norm(above - p)) / V_LINE + 6
        if m.ok and len(m.traj) > 2 * n_fair:  # the IK jumps between branches on the way: a joint move is quicker and checked
            ctx.note("across: joint move instead", {"button": btn.idx, "steps": len(m.traj), "fair": round(n_fair)})
        elif m.ok:
            yield from ctx.run({arm: m}, "across")
            moved = True
    if not moved:
        q, ok = arms.solve(arm, tuple(above), R, ctx.q[arm], seeds=24, iters=60)
        if not ok:
            ctx.note("press: no pose above the button", btn.idx, "arm", arm)
            return False
        m = safe_joint_move(arms, arm, ctx.q[arm], q, OPEN, via=ctx.shell.q_wide[arm], v=V_JOINT, tol=0.012, cap=70, what="to_button",
                            obstacles=obstacles)
        yield from ctx.run({arm: m}, "to_button")
    p, _ = tcp(ctx, arm)
    m = Line(arms, arm, ctx.q[arm], p, hover, R, OPEN, v=V_LINE, v_end=0.006, end_len=0.02, lim=0.08, settle_tol=0.006, cap=30, what="descend")
    if not m.ok:
        ctx.note("press: no straight way down", btn.idx, "arm", arm)
        return False
    yield from ctx.run({arm: m}, "descend")
    yield from ctx.steps(1)
    return True


# ---------------------------------------------------------------------------------------------------------------- one press

class _Hand:
    """Sends one hand straight down over (x, y) to a chosen fingertip height, one control step at a time (IK from the last target)."""

    def __init__(self, ctx, arm, R, x, y):
        self.ctx, self.arm, self.R, self.x, self.y = ctx, arm, R, x, y
        self.q = ctx.tq[arm].clone()
        self.q0 = self.q.clone()

    def to(self, z_tip):
        q, ok = self.ctx.arms.follow(self.arm, np.array([self.x, self.y, z_tip + TIP]), self.R, self.q)
        if ok:
            self.q = q
        self.ctx.tq[self.arm] = self.q.clone()


def press_once(ctx, arm, btn, R):
    """One press of `btn` from its hover (the hand must be there). -> 'pressed' (counted) | 'shallow' | 'no_stop' (not counted). The first press, or the next one after a press whose stop is not trusted, finds the stop.

    Pressing is force-limited, like the official demonstrations (the planner's fingertips go down to the cap's bottom and straight back
    up, never below it): close to the cap the hand is only ever sent LEAD below where it is measured, so it pushes with a bounded force
    and stops by itself when the cap bottoms out (the measured hand stops going down). A press that came to rest on the cap's bottom
    or went on deeper is a press (also when the fingers were pushed apart: the cap goes down before they spread); one that stayed
    above the cap's bottom is not.
    The cap is sometimes pushed ~1 cm deeper than its usual bottom; V1R then learned that deeper "stop" and released the hand only a
    few mm above the cap's rest top, so the cap, which follows the finger up with a lag, had not sprung back fully and the next presses
    did not take (V1R official failures: nearly all ran out of steps one or two presses short). The release height is now taken from
    the highest bottom a clean press found."""
    arms = ctx.arms
    x, y = (float(v) for v in aim(btn, R))
    g0 = float(ctx.grip[arm])
    rec = {"deep": 9.0, "dgrip": 0.0, "dxy": 0.0}
    first = btn.stop is None or btn.soft
    top_seen = btn.top if btn.stop is None else max(btn.top, btn.stop + 0.012)
    hand = _Hand(ctx, arm, R, x, y)

    def sample():
        pq, _ = arms.fk(arm, ctx.q[arm])
        tz = float(pq[2]) - TIP
        rec["deep"] = min(rec["deep"], tz)
        rec["dgrip"] = max(rec["dgrip"], abs(float(ctx.grip[arm]) - g0))
        if tz < top_seen + 0.01:  # how far the hand is pushed sideways off the aim while it presses
            rec["dxy"] = max(rec["dxy"], float(math.hypot(float(pq[0]) - x, float(pq[1]) - y)))
        return tz

    # 1. quick presses: fast down to just above the stop (the cap's rest top is ~5 mm above it)
    z = float(arms.fk(arm, ctx.tq[arm])[0][2]) - TIP
    if not first:
        # a stop seen once may be too deep (fingertip slid): approach it more carefully until a quick press has confirmed it
        ap = btn.stop + (APPROACH if len(btn.held) >= 2 else APPROACH + 0.008)
        while z > ap:
            z = max(ap, z - V_DOWN)
            hand.to(z)
            yield
            sample()
    # 2. force-limited: sent LEAD below the measured hand until it stops going down (bottomed out), reaches the stop, slips past it, or
    #    reaches the floor
    floor = max(TZ + 0.006, top_seen - SEEK_BELOW) if first else btn.stop - FLOOR
    hz, how, n = [], None, 0
    cmd = float(arms.fk(arm, ctx.tq[arm])[0][2]) - TIP
    while n < PRESS_CAP:
        tz = sample()
        far = (top_seen if first else btn.stop + 0.006) + FAR_ABOVE
        # never sent back up: if something lifts the hand, a target that follows it up would carry it away (held-out s101 layout 4:
        # a hand bounced off the cap was carried 23 cm up and that height kept as the button's stop)
        cmd = min(cmd, max(floor, tz - (LEAD_FAR if tz > far else LEAD)))
        hand.to(cmd)
        yield
        n += 1
        tz = sample()
        hz.append(tz)
        if not first and tz < btn.stop - SLIP:
            how = "slip"
            break
        if n >= 4 and abs(hz[-3] - hz[-1]) < 2 * STILL:  # not moving (going up is not coming to rest)
            how = "still"
            break
        if tz <= floor + 0.001:
            how = "floor"
            break
    for _ in range(HOLD_MIN - 1):  # stay down a moment (a press needs the cap held at its bottom for a while), with the same bounded push
        cmd = min(cmd, max(floor, sample() - LEAD))
        hand.to(cmd)
        yield
        sample()
    deep = rec["deep"]
    rest = hz[-1] if hz else deep  # where the hand came to rest
    pried = rec["dgrip"] > PRIED
    if first:
        start = float(arms.fk(arm, hand.q0)[0][2]) - TIP
        went_down = deep < top_seen - 0.01  # the lowest point (not the last one: the hand can be bounced up afterwards)
        if how == "still" and not went_down and (start - deep < DROP_MIN or rest > btn.top + ABOVE_TOP):
            how = "blocked"  # the hand did not go down (held by something else, or did not move): not a press
        # came to rest on the cap's bottom, or went on below the seen top in any way (on past the bottom, fingers pushed apart, bounced):
        # the cap was pressed (simulator truth on held-out: every such slow press registered exactly once)
        verdict = "pressed" if (how == "still" or went_down) else "no_stop"
        if verdict == "pressed":
            # a usable stop: the hand came to rest at its lowest point (not bounced up), not above where vision saw the top
            clean = how == "still" and not pried and rec["dxy"] <= DXY_MAX and rest - deep <= BOUNCE and rest <= btn.top + ABOVE_TOP
            if clean:
                btn.held = ([] if btn.soft else btn.held) + [rest]
                btn.stop = float(np.median(btn.held))
                btn.soft = False
            elif btn.stop is None:
                btn.stop = rest if how == "still" else None
                btn.soft = True
        else:
            btn.soft = btn.stop is not None
        ctx.note("button learned", {"button": btn.idx, "stop": None if btn.stop is None else round(btn.stop, 4), "seen_top": round(btn.top, 4),
                                    "how": how, "rest": round(rest, 4), "steps": n, "dgrip": round(rec["dgrip"], 3), "dxy_mm": round(1000 * rec["dxy"], 1),
                                    "soft": btn.soft})
    else:
        if how == "still" and rest <= min(btn.stop + HIGH_MAX, btn.top + ABOVE_TOP):
            verdict = "pressed"  # came to rest on the cap's bottom (truth: registered)
            if not pried and rec["dxy"] <= DXY_MAX and rest >= btn.stop - SLIP and rest - deep <= BOUNCE:
                if rest > btn.stop + SLIP:
                    btn.held = []  # the stop had been learned on a press that went deeper than the cap's usual bottom
                btn.held.append(rest)
                btn.stop = float(np.median(btn.held))
            else:
                btn.soft = True  # counted (a little pushed apart / off: truth says it registered), but find the stop again
        elif how in ("slip", "floor") or deep < btn.stop - SLIP:
            # went on below the usual bottom: the cap was pushed deeper than usual, or the fingers were pushed apart and slid down after
            # pressing it (truth, force-limited presses: registered, 8 of 8)
            verdict = "pressed"
            btn.soft = btn.soft or pried
        else:
            verdict = "shallow"  # never came to rest near the bottom: not counted; find it again slowly
            btn.soft = True
    # back up and wait for the release
    p1, _ = tcp(ctx, arm)
    top_z = btn.hover_z()
    traj, _ = _path(ctx, arm, p1, np.array([x, y, top_z + TIP]), R, V_UP)
    yield from ctx.run({arm: Path(traj, OPEN, settle_tol=0.02, cap=0, what="unpress")}, None)
    high, n = 0, 0
    clear = btn.clear_z()
    while n < DWELL_CAP:
        tz = tip_z(ctx, arm)
        high = high + 1 if tz >= clear else 0
        if high >= DWELL:
            break
        yield
        n += 1
    if rec["dgrip"] > PRIED:
        ctx.note("press: fingers pushed apart", {"button": btn.idx, "dgrip": round(rec["dgrip"], 3), "verdict": verdict})
    btn.log.append((ctx.t, arm, verdict, how, None if btn.stop is None else round(1000 * (deep - btn.stop), 1), round(rec["dgrip"], 3),
                    round(1000 * rec["dxy"], 1)))
    return verdict


def press_n(ctx, arm, btn, R, n, on_press):
    """Press `btn` n times; on_press(count) after each counted press. -> number counted (== n unless it gave up)."""
    count, failed = 0, 0
    while count < n:
        v = yield from press_once(ctx, arm, btn, R)
        if v == "pressed":
            count += 1
            btn.presses += 1
            on_press(count)
        else:
            # not counted (an extra press fails at once, a missing one can still be made): the hand went all the way down without being
            # held up (the cap missed), or the fingers were pushed apart around it
            failed += 1
            ctx.note("press not counted", v, btn.idx, btn.log[-1])
            if failed > RETRIES:
                return count
    return count


# ---------------------------------------------------------------------------------------------------------------- jobs and arms

@dataclass
class Job:
    idx: int
    button: Button
    n: int
    what: str
    arm: int = 0
    done: bool = False


def button_arms(xs):
    """One hand per button (0 left, 1 right) from the buttons' x: the leftmost is the left hand's, the rightmost the right hand's, one in
    between goes to the hand whose own button is nearer to it (short moves for that hand, the other hand stays far away). The hands
    never trade places (held-out s112: a middle button pressed by one hand and then by the other made them cross and slowed both).
    Ties go to the left hand (the official demos: left hand on both red buttons, right hand on the blue one)."""
    xs = [float(x) for x in xs]
    if len(xs) == 1:
        return [0 if xs[0] <= 0 else 1]
    order = sorted(range(len(xs)), key=lambda k: xs[k])
    lo, hi = xs[order[0]], xs[order[-1]]
    out = [0] * len(xs)
    out[order[-1]] = 1
    for k in order[1:-1]:
        out[k] = 0 if xs[k] - lo <= hi - xs[k] + 1e-9 else 1
    return out


MARGIN = int(_env("PBN_MARGIN", 3))  # control steps between one job's last confirmed release and the next job's first press
SEP = _env("PBN_SEP", 0.12)  # x between the two hands' buttons


def run_jobs(ctx, jobs, z_high, obstacles=None, end_home=True):
    """Both arms work through the jobs in order, strictly one job pressing at a time. Each arm does its own jobs; it goes to its next
    button as soon as the other hand (where it is and where it is going) is SEP away on its own side, so it is waiting there when its
    turn comes; a hand that waits for a later job and is in the way of an earlier one makes way (goes home). Both hands end at home;
    end_home=False: a hand done with its jobs rises and goes to the observation pose while the other one still has jobs, and the last
    one stays up over its button (the reset comes after the script's check).
    -> state dict (k = jobs done, abort)."""
    st = {"k": 0, "t_free": 0, "target": [None, None], "at": [None, None], "blocked": [None, None], "pressing": [False, False],
          "abort": False, "parked": [True, True]}
    yaws = {a: hand_yaw(ctx.arms, a) for a in (0, 1)}
    Rs = {a: hand_rot(yaws[a]) for a in (0, 1)}

    def x_now(a):
        return float(tcp(ctx, a)[0][0])

    def clear(arm, x):
        o = 1 - arm
        xs = [x_now(o)] + ([st["target"][o]] if st["target"][o] is not None else [])
        return min(xs) >= x + SEP if arm == 0 else max(xs) <= x - SEP

    def must_make_way(arm, my_idx):
        b = st["blocked"][1 - arm]
        return b is not None and b < my_idx and not st["pressing"][arm]

    def park(arm):
        st["target"][arm] = None
        if st["at"][arm] is not None:
            yield from rise_to(ctx, arm, z_high)
        st["at"][arm] = None
        m = safe_joint_move(ctx.arms, arm, ctx.q[arm], ctx.q_start[arm], 1.0, via=ctx.shell.q_wide[arm], v=V_JOINT, tol=0.02, cap=80, what="park")
        yield from ctx.run({arm: m}, "park")
        st["parked"][arm] = True

    def worker(arm):
        mine = [j for j in jobs if j.arm == arm]
        i = 0
        while i < len(mine) and not st["abort"]:
            j = mine[i]
            b = j.button
            # 1. go to its button once the other hand is out of the way
            if st["at"][arm] != b.idx:
                while not clear(arm, float(b.xy[0])):
                    if st["abort"]:
                        break
                    st["blocked"][arm] = j.idx
                    if must_make_way(arm, j.idx) and not st["parked"][arm]:
                        yield from park(arm)
                    yield
                st["blocked"][arm] = None
                if st["abort"]:
                    break
                st["target"][arm] = float(b.xy[0])
                st["parked"][arm] = False
                ok = yield from goto(ctx, arm, b, Rs[arm], z_high, obstacles, near=st["at"][arm] is not None)
                if not ok:
                    st["abort"] = True
                    ctx.result["fail"] = f"no way to button {b.idx}"
                    break
                st["at"][arm] = b.idx
                ctx.note("at button", {"job": j.idx, "button": b.idx, "arm": arm})
            # 2. its turn
            while not (st["k"] == j.idx and ctx.t >= st["t_free"]):
                if st["abort"]:
                    break
                if must_make_way(arm, j.idx):
                    ctx.note("make way", {"arm": arm, "for_job": st["blocked"][1 - arm]})
                    yield from park(arm)
                    break
                yield
            if st["abort"]:
                break
            if st["at"][arm] != b.idx:
                continue  # made way: go back to it when the other hand has passed
            # 3. press
            st["pressing"][arm] = True
            ctx.note("press start", {"job": j.idx, "what": j.what, "n": j.n, "arm": arm})

            def on_press(c, j=j):
                ctx.result[f"job{j.idx}"] = c

            got = yield from press_n(ctx, arm, b, Rs[arm], j.n, on_press)
            st["pressing"][arm] = False
            if got < j.n:
                st["abort"] = True
                ctx.result["fail"] = f"press gave up on job {j.idx} ({got}/{j.n})"
                break
            j.done = True
            st["k"] = j.idx + 1
            st["t_free"] = ctx.t + MARGIN
            st["target"][arm] = None
            ctx.note("job done", {"job": j.idx, "what": j.what, "n": j.n, "t": ctx.t})
            i += 1
        # no job left (or given up): rise and go home (end_home=False: out of the other hand's way, or stay up when it was the last)
        st["target"][arm] = None
        if st["at"][arm] is not None:
            yield from rise_to(ctx, arm, z_high)
        st["at"][arm] = None
        if end_home:
            m = safe_joint_move(ctx.arms, arm, ctx.q[arm], ctx.q_start[arm], 1.0, via=ctx.shell.q_wide[arm], v=V_JOINT, tol=0.02, cap=80, what="home")
            yield from ctx.run({arm: m}, "home")
        elif st["k"] < len(jobs) and not st["abort"]:
            m = safe_joint_move(ctx.arms, arm, ctx.q[arm], ctx.shell.q_wide[arm], 1.0, v=V_JOINT, tol=0.03, cap=80, what="out")
            yield from ctx.run({arm: m}, "out")
        st["parked"][arm] = True

    yield from ctx.parallel(worker(0), worker(1))
    return st
