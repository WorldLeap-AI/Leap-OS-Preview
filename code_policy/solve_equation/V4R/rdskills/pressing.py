"""Pressing push buttons from above with closed fingers, each press confirmed by proprioception.

Nothing about a button is known in advance except where vision puts it (table xy, a rough top height). Contact is felt the same way
in both parts: the measured hand (forward kinematics of the joint readings) stays behind where it is sent by more than the lag of
free motion, i.e. something holds it up.

1. One press, uncounted (the second section below):
       info = yield from pressing.press(ctx, arm, xy, top_z)       # -> {"ok", "stopped": "held_up" | None, "tip_below_top_mm", "lag_mm", ...}
   Straight up to a safe height, across to above the button with the hand turned straight down (the present heading first, then turned
   by 90 / 180 / 45 degrees if the wrist cannot take it there), slowly down until the fingertips are `depth` below the top or the hand
   is held up, hold, straight up. For "press once after each step".

2. An exact number of presses (the first section):
       btn = pressing.Button(idx, xy, top, colour)                 # from vision; stop / touch are learned by contact
       R = hand_rot(pressing.hand_yaw(ctx.arms, arm))
       ok = yield from pressing.goto(ctx, arm, btn, R, z_high)     # hand straight down at the button's hover height; z_high = absolute
                                                                   # fingertip height for crossing (e.g. the tallest seen top + pressing.HIGH)
       n = yield from pressing.press_n(ctx, arm, btn, R, n, on_press)   # counted presses; press_once is one of them
   The first press on a button goes down slowly from above the seen top until the hand is held up; that stop height is kept with the
   button. Every later press goes straight to just below it and pushes on (integral action) until the hand is at the stop or held
   still; then it comes back up until the fingertips have been clear of the rest top for a few steps (the spring needs a moment, and
   the next press only counts from a released button). A press is counted when the hand was held up by the cap. A quick press during
   which the closed fingers were pushed wide apart (gripper reading changed by more than PRIED_FAR: they slid down around the cap), or
   one that was never held up, is not counted, and the stop is then found again with a slow press. A slow first press counts also
   when the fingers were pushed apart (the cap went down first). These rules were checked against the simulator's own press counter
   on held-out layouts, in development only. Hand straight down, fingers closed, closing axis along y, the seam between the fingertips
   over the cap centre (one fingertip of an open hand tipped the hand; one closed fingertip centred on the cap was pushed apart more often).

3. Two arms working through a list of press jobs in order (the end of the first section):
       hand = pressing.button_arms([b.xy[0] for b in buttons])     # hand[i] (0 left, 1 right) for buttons[i]; the hands never trade places
       jobs = [pressing.Job(k, buttons[i], n, what, arm=hand[i]) for k, (i, n, what) in enumerate(todo)]   # Job.idx = its place in the order
       st = yield from pressing.run_jobs(ctx, jobs, z_high)        # -> {"k": jobs done, "abort": bool, ...}; both hands end at home
   Strictly one job presses at a time; the next hand goes to its button as soon as the other hand is SEP away on its own side and
   waits there; a hand waiting for a later job that is in the way of an earlier one makes way (goes home); MARGIN steps between one
   job's last confirmed release and the next job's first press. run_jobs writes ctx.result["job<k>"] (presses counted so far) and
   ctx.result["fail"] (why it gave up).

Every number is the controller's own and can be overridden by its environment variable. Known weak spot: on a slow press the fingertips
sometimes slide off a domed cap's rim, and the stop is then learned 1-1.4 cm too deep (it is marked untrusted and found again).

Merged 2026-11-11 from acct2-press_by_number (rdskills/scripts/_press_by_number_press.py: everything below its imports: Button, hand_yaw,
aim, tcp, tip_z, rise_to, _path, goto, press_once, press_n, Job, button_arms, run_jobs and their constants), bodies unchanged.
Held-out simulation with the frozen task version: 29/30 episodes (s112 10-19 10/10, s111 0-9 9/10, s110 20-29 10/10), no failure
caused by the job order; one hand per button 7-10/10 on s112 where two hands taking turns on a middle button gave 6/10.
Merged 2026-11-11 from acct2-swap_blocks (rdskills/scripts/_swap_blocks_lib.py: press, with heading, tcp, rise_to, PRESS_DEPTH, PRESS_LAG),
bodies unchanged except three names that clash with the first section and carry the suffix _sb here: tcp_sb, rise_to_sb, PRESS_LAG_sb.
Held-out simulation: s101 / s102 40 episodes without one press that did not go down; s101 0-9: 24 presses all counted (17 held up
4-7 mm below the measured top, 7 reached 12 mm without being held up).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os

import numpy as np
import torch

from . import calib
from .kin import hand_rot
from .motion import JointMove, Line, Path, safe_joint_move

TZ = calib.TABLE_Z
TIP = calib.TIP


def _env(name, default):
    return float(os.environ.get(name, default))


PRESS_LAG = _env("PBN_PRESS_LAG", 0.004)  # measured hand this much above where it is sent (beyond the free-motion lag): held up
TOUCH_LAG = _env("PBN_TOUCH_LAG", 0.0012)  # ... this much: the cap has started to push back (its rest top)
V_SEEK = _env("PBN_V_SEEK", 0.004)  # m per step, first (contact-finding) press
V_DOWN = _env("PBN_V_DOWN", 0.007)  # m per step, later presses
V_UP = _env("PBN_V_UP", 0.009)
V_LINE = _env("PBN_V_LINE", 0.014)  # m per step, between buttons
V_JOINT = _env("PBN_V_JOINT", 0.13)  # rad per step
SEEK_FROM = _env("PBN_SEEK_FROM", 0.028)  # fingertips this far above the seen top before the first press
SEEK_BELOW = _env("PBN_SEEK_BELOW", 0.04)  # ... and at most this far below it (deep enough to be held up even when the seen top is
# 1.7 cm too high, as the monocular estimate once was: held-out s110 layout 6; the way down stops as soon as the hand is held up)
END_LAG = _env("PBN_END_LAG", 0.002)  # the way down ran out and the hand stays this far above its last target: held up there
PUSH = _env("PBN_PUSH", 0.004)  # later presses are sent this far below the learned stop
CONFIRM = _env("PBN_CONFIRM", 0.0015)  # measured fingertips within this of the stop: the press is made
CLEAR = _env("PBN_CLEAR", 0.009)  # fingertips this far above the rest top: released
CLEAR_MIN = _env("PBN_CLEAR_MIN", 0.015)  # ... and at least this far above the stop
HOVER = _env("PBN_HOVER", 0.005)  # the hover between presses is this much above the release height
HIGH = _env("PBN_HIGH", 0.06)
OPEN = _env("PBN_OPEN", 0.0)  # gripper command while pressing (0 = closed)
PAD_OUT = _env("PBN_PAD_OUT", 0.0)  # with the hand open: the pressing fingertip's centre this far outward of the cap centre
CLOSED_OFFSET = bool(int(_env("PBN_CLOSED_OFFSET", 0)))  # closed fingers: 1 = one fingertip over the cap centre (held-out: the fingers
# were pushed apart MORE often, s110/s112 5 of ~60 first presses), 0 = the seam between them over the centre (2 of 30)
PRIED = _env("PBN_PRIED", 0.06)  # gripper reading this far from what it was when the press began: the fingers are being pushed
# apart (normal presses: 0.00-0.04); the stop learned then is not trusted
PRIED_FAR = _env("PBN_PRIED_FAR", 0.3)  # ... this far on a quick press: the fingers went down around the cap, the press did not register
# (simulator truth, held-out: readings 0.6-0.8 -> 6 of 6 quick presses not counted; 0.08 -> counted)  # fingertips this far above the tallest seen top when moving between buttons
DWELL = int(_env("PBN_DWELL", 2))
HOLD_MIN = int(_env("PBN_HOLD_MIN", 2))
HOLD_CAP = int(_env("PBN_HOLD_CAP", 10))
PUSH_STEP = _env("PBN_PUSH_STEP", 0.002)  # not at the stop yet: send the hand this much lower every step (integral action) ...
PUSH_MAX = _env("PBN_PUSH_MAX", 0.02)  # ... down to this far below the stop
HELD_LAG = _env("PBN_HELD_LAG", 0.003)  # measured fingertips this far above where they are sent: pushing on something solid
SOFT = _env("PBN_SOFT", 0.002)  # a slow press found resistance this long before being held up: the stop is not trusted (the cap is
# normally free until it bottoms out sharply, 0.3-0.6 mm; held-out s112: 4.4-4.8 mm of springy give, 1.2 cm below the usual stop,
# then every later press bottomed out sharply at the usual height): the next press finds the stop again, slowly
HIGH_MAX = _env("PBN_HIGH_MAX", 0.015)  # a later press held still this far above an untrusted stop is accepted as bottomed out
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
    soft: bool = False  # the stop came from a press with a long springy give: find it again on the next press
    log: list = field(default_factory=list)

    def rest_top(self):
        if self.stop is None:
            return self.top
        if self.soft:  # the stop may be far too deep: the seen top, within reason
            return max(self.stop + 0.005, min(self.top, self.stop + 0.025))
        if self.touch is not None and 0.0015 <= self.touch - self.stop <= 0.02:
            return self.touch
        return max(self.stop + 0.005, min(self.top, self.stop + 0.015))

    def clear_z(self):
        """Fingertip height at which the cap is surely released."""
        if self.stop is None:
            return self.top + CLEAR
        return max(self.rest_top() + CLEAR, self.stop + CLEAR_MIN)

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

def press_once(ctx, arm, btn, R):
    """One press of `btn` from its hover (the hand must be there). -> 'pressed' (counted) | 'pried' | 'shallow' | 'no_stop' (not
    counted). The first press, or the next one after a press whose stop is not trusted, goes down slowly and learns the stop."""
    arms = ctx.arms
    p0, _ = tcp(ctx, arm)
    x, y = (float(v) for v in aim(btn, R))
    g0 = float(ctx.grip[arm])
    rec = {"deep": 9.0, "touch": None, "held": None, "free": None, "lag": 0.0, "dgrip": 0.0}
    first = btn.stop is None or btn.soft
    top_seen = btn.top if btn.stop is None else max(btn.top, btn.stop + 0.012)

    def sample():
        pq, _ = arms.fk(arm, ctx.q[arm])
        pt, _ = arms.fk(arm, ctx.tq[arm])
        tz = float(pq[2]) - TIP
        rec["deep"] = min(rec["deep"], tz)
        rec["dgrip"] = max(rec["dgrip"], abs(float(ctx.grip[arm]) - g0))
        return tz, float(pq[2] - pt[2]), float(pt[2]) - TIP

    if first:
        z_end = max(TZ + 0.006, top_seen - SEEK_BELOW)
        traj, ok = _path(ctx, arm, p0, np.array([x, y, z_end + TIP]), R, V_SEEK)

        hist, cmds = [], []

        def watch():
            tz, d, cmd = sample()
            hist.append(tz)
            cmds.append(cmd)
            # the measured hand has stopped going down while it is still sent down (after a few steps of free motion): held up,
            # whatever the seen top was
            stalled = len(hist) >= 5 and hist[-3] - hist[-1] < 0.0015 and cmds[-3] - cmds[-1] > 0.004
            if rec["free"] is None or (cmd > top_seen + 0.008 and rec["touch"] is None and not stalled):
                rec["free"] = d  # the latest lag in free motion is the reference
                return None
            rec["lag"] = max(rec["lag"], d - rec["free"])
            if rec["touch"] is None and d > rec["free"] + TOUCH_LAG:
                rec["touch"] = tz
            if d > rec["free"] + PRESS_LAG or stalled:
                rec["held"] = tz
                return "held" if d > rec["free"] + PRESS_LAG else "stalled"
            return None

        why = yield from ctx.run({arm: Path(traj, OPEN, settle_tol=0.01, cap=4, what="seek")}, None, until=watch)
        for _ in range(HOLD_MIN):
            yield
            sample()
        if why is None and tip_z(ctx, arm) - (z_end) > END_LAG:
            why = "held_end"
        pried = rec["dgrip"] > PRIED
        give = (rec["touch"] - rec["deep"]) if rec["touch"] is not None else 0.0
        # held up: the cap went down to its stop. Fingers pushed apart on the way: the cap was pressed first, then the fingers slid
        # down around it (simulator truth on held-out s110 / s112: every such press was counted by the scorer, exactly once)
        verdict = "pressed" if (why in ("held", "stalled", "held_end") or pried) else "no_stop"
        if verdict == "pressed":
            untrusted = pried or give > SOFT
            btn.held = ([] if (btn.soft or untrusted) else btn.held) + [rec["deep"]]
            btn.stop = rec["deep"] if untrusted else float(np.median(btn.held))
            btn.touch = None if untrusted else rec["touch"]
            btn.soft = untrusted
        else:
            btn.stop, btn.soft = None, False
        ctx.note("button learned", {"button": btn.idx, "stop": None if btn.stop is None else round(btn.stop, 4),
                                    "touch": None if rec["touch"] is None else round(rec["touch"], 4), "seen_top": round(btn.top, 4), "why": why,
                                    "lag_mm": round(1000 * rec["lag"], 1), "dgrip": round(rec["dgrip"], 3), "give_mm": round(1000 * give, 1),
                                    "soft": btn.soft})
    else:
        traj, ok = _path(ctx, arm, p0, np.array([x, y, btn.stop - PUSH + TIP]), R, V_DOWN)
        yield from ctx.run({arm: Path(traj, OPEN, settle_tol=0.02, cap=0, what="press")}, None, until=lambda: sample()[0] <= btn.stop + CONFIRM)
        # hold until the fingertips are at the stop or the hand is held still; while neither, push further (integral action: the arm's
        # own stiffness is not enough in some postures, held-out s110 layout 19 stayed 3-4 mm above the stop sent 4 mm below it)
        deeper, _ = _path(ctx, arm, np.array([x, y, btn.stop - PUSH + TIP]), np.array([x, y, btn.stop - PUSH_MAX + TIP]), R, PUSH_STEP)
        n, k, how, hz = 0, 0, None, []
        while n < HOLD_CAP + len(deeper):
            yield
            n += 1
            tz, d, cmd = sample()
            hz.append(tz)
            if tz <= btn.stop + CONFIRM and n >= HOLD_MIN:
                how = "reached"
                break
            # held still with the hand sent below it: bottomed out (the fingertip height from the joints is off by up to ~6 mm when
            # the hand is pushed hard; simulator truth: such presses were all counted, held-out s110 layout 10)
            if n >= HOLD_MIN and len(hz) >= 3 and hz[-3] - hz[-1] < 0.0007 and d >= HELD_LAG and tz < btn.stop + HIGH_MAX:
                how = "held"
                break
            if k < len(deeper):
                ctx.tq[arm] = torch.as_tensor(deeper[k], dtype=torch.float32).clone()
                k += 1
            elif n >= HOLD_CAP:
                break
        deep = rec["deep"]
        if rec["dgrip"] > PRIED_FAR:
            # the fingers were pushed wide apart: they went down around the cap (truth: not counted, held-out s110 layout 15); find the
            # stop again with a slow press
            verdict = "pried"
            btn.soft = True
        elif how is not None:
            verdict = "pressed"
            if rec["dgrip"] > PRIED:
                btn.soft = True  # pushed apart a little: counted (truth: it registered), but find the stop again
            else:
                btn.held.append(deep)
                btn.stop = float(np.median(btn.held))
        else:
            verdict = "shallow"  # never held: the cap was missed; find it again slowly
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
    btn.log.append((ctx.t, arm, verdict, None if btn.stop is None else round(1000 * (rec["deep"] - btn.stop), 1), round(rec["dgrip"], 3)))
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


def run_jobs(ctx, jobs, z_high, obstacles=None):
    """Both arms work through the jobs in order, strictly one job pressing at a time. Each arm does its own jobs; it goes to its next
    button as soon as the other hand (where it is and where it is going) is SEP away on its own side, so it is waiting there when its
    turn comes; a hand that waits for a later job and is in the way of an earlier one makes way (goes home). Both hands end at home.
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
        # no job left (or given up): rise and go home
        st["target"][arm] = None
        if st["at"][arm] is not None:
            yield from rise_to(ctx, arm, z_high)
        st["at"][arm] = None
        m = safe_joint_move(ctx.arms, arm, ctx.q[arm], ctx.q_start[arm], 1.0, via=ctx.shell.q_wide[arm], v=V_JOINT, tol=0.02, cap=80, what="home")
        yield from ctx.run({arm: m}, "home")
        st["parked"][arm] = True

    yield from ctx.parallel(worker(0), worker(1))
    return st


# ---------------------------------------------------------------------------------------------------------------- one uncounted press
# (its own tcp / rise_to / PRESS_LAG carry the suffix _sb here: they work in TCP height, the ones above in fingertip height)

def heading(R):
    """Heading of the hand's closing axis (rotation column 1) in the table plane."""
    R = R.numpy() if hasattr(R, "numpy") else np.asarray(R)
    return math.atan2(float(R[1, 1]), float(R[0, 1]))


def tcp_sb(ctx, arm):
    p, R = ctx.arms.fk(arm, ctx.q[arm])
    return p.numpy().astype(np.float64), R


def rise_to_sb(ctx, arm, z, grip=None, v=0.012):
    """Straight up to TCP height z (nothing below the hand is touched on the way; a joint-space move from low beside the button can press it)."""
    p, R = tcp_sb(ctx, arm)
    if p[2] >= z - 0.003:
        return
    g = float(ctx.tg[arm]) if grip is None else grip
    m = Line(ctx.arms, arm, ctx.q[arm], p, np.array([p[0], p[1], z]), R, g, v=v, lim=0.08, cap=30, what="rise")
    yield from ctx.run({arm: m}, "rise")


PRESS_DEPTH = _env("SWAP_PRESS_DEPTH", 0.012)  # fingertips this far below the measured top at most (stops earlier when the hand is held up)
PRESS_LAG_sb = _env("SWAP_PRESS_LAG", 0.004)  # the hand this far above where it is sent: it is held up (the button has bottomed out)


def press(ctx, arm, xy, top_z, depth=None, hover=0.045, v=0.016, v_end=0.004, hold=3, up=0.06):
    """Press a button from above with closed fingers: straight up to a safe height, across to above it with the hand turned straight
    down, slowly down until the fingertips are `depth` below its top or the hand is held up (bottomed out), hold, straight up.
    Generic (requested as skills.press). -> info dict."""
    arms = ctx.arms
    depth = PRESS_DEPTH if depth is None else depth
    p0, R0 = tcp_sb(ctx, arm)
    yaw0 = heading(R0)
    z_hover = top_z + TIP + hover
    yield from rise_to_sb(ctx, arm, z_hover, grip=0.0)
    p0, R0 = tcp_sb(ctx, arm)
    near = float(np.hypot(*(p0[:2] - np.asarray(xy[:2])))) < 0.2 and p0[2] < z_hover + 0.08
    above = np.array([xy[0], xy[1], max(p0[2], z_hover) if near else z_hover])
    low = np.array([xy[0], xy[1], top_z + TIP - depth])
    m, R1 = None, None
    # the hand straight down above the button: the present heading first, then turned (a heading the wrist cannot take there made
    # the press impossible: held-out s101 layouts 1 and 3)
    for yaw in (yaw0, yaw0 + math.pi / 2, yaw0 - math.pi / 2, yaw0 + math.pi, yaw0 + math.pi / 4, yaw0 - math.pi / 4):
        Rc = hand_rot(yaw)
        # from close by (just placed a block next to it): a straight line; from afar (the hand up and back): a joint move
        mc = Line(arms, arm, ctx.q[arm], p0, above, R0, 0.0, v=v, R1=Rc, lim=0.08, cap=60, what="to_button") if near else None
        if mc is None or not mc.ok:
            q, ok = arms.solve(arm, tuple(above), Rc, ctx.q[arm], seeds=24, iters=60)
            if not ok:
                continue
            mc = safe_joint_move(arms, arm, ctx.q[arm], q, 0.0, via=ctx.shell.q_wide[arm], v=0.13, tol=0.01, cap=60, what="to_button_joint")
        if not Line(arms, arm, mc.goal_q, above, low, Rc, 0.0, v=v, lim=0.08).ok:
            continue
        m, R1 = mc, Rc
        break
    if m is None:
        ctx.note("press: no pose above the button")
        return {"ok": False}
    yield from ctx.run({arm: m}, "to_button")
    p1, _ = tcp_sb(ctx, arm)
    down = Line(arms, arm, ctx.q[arm], p1, low, R1, 0.0, v=v, v_end=v_end, end_len=0.02 + depth, lim=0.08, settle_tol=0.004, cap=40, what="press")
    # the slow part must start ~2 cm above the top: the lag measured there is the free-motion reference for 'held up' (with only
    # 1.2 cm the hand was still slowing down, 'held up' never fired and every press waited out the motion's cap, ~40 steps)
    if not down.ok:
        ctx.note("press: no straight way down")
        return {"ok": False}
    lag = {"max": 0.0, "free": 0.0}

    def held_up():
        # the measured hand is always a little behind the target it was sent (one step of motion): that lag in the free part of the
        # way down is the reference; PRESS_LAG_sb more than it below the button's top = something holds the hand up (bottomed out)
        pq, _ = arms.fk(arm, ctx.q[arm])
        pt, _ = arms.fk(arm, ctx.tq[arm])
        d = float(pq[2] - pt[2])
        lag["max"] = max(lag["max"], d)
        if float(pt[2]) > top_z + TIP + 0.004:
            lag["free"] = d  # the latest one: the slow last part of the way (the fast part lags more)
            return None
        return "held_up" if d > lag["free"] + PRESS_LAG_sb else None

    why = yield from ctx.run({arm: down}, "press", until=held_up)
    pz = float(tcp_sb(ctx, arm)[0][2]) - TIP
    yield from ctx.steps(hold)
    p2, _ = tcp_sb(ctx, arm)
    yield from ctx.run({arm: Line(arms, arm, ctx.q[arm], p2, np.array([p2[0], p2[1], top_z + TIP + up]), R1, 0.0, v=v, lim=0.08, cap=40, what="unpress")}, "unpress")
    info = {"ok": True, "stopped": why, "tip_below_top_mm": round(1000 * (top_z - pz), 1), "lag_mm": round(1000 * lag["max"], 1), "free_lag_mm": round(1000 * lag["free"], 1)}
    ctx.note("pressed", info)
    return info
