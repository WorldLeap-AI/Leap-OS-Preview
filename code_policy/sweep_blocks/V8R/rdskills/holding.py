"""Firm hold: what is sent to the fingers while a hand holds something, which finger meets a thing first, and what squeeze a hold gets.

Off by default. The environment variable RDSK_HOLD switches parts on (a comma list; `firm` = `closed,lead`):
  closed  once a hand holds something (its fingers are stopped short of the command by a thing between them), every gripper command
          that is not an opening is replaced by fully closed (0.0) until the script opens the hand or the hand is found empty;
  lead    the tool centre point used for all planning lies LEAD_Y (2.5 mm, RDSK_HOLD_LEAD in metres) off the midpoint of the fingers,
          toward the finger whose joint the gripper reading reports, so that this finger meets a thing first when the hand closes;
  even    when the reading goes UP while the hand is being closed and the arm stands still (the read finger has been pushed back:
          the hold is turning one-sided), the command is raised for EVEN_STEPS steps to the reading + EVEN_UP (the other finger
          comes back out level with the read one), then the script's closing goes on: the squeeze starts again from level fingers;
  check   skills.pick counts a hand whose reading has fallen to empty during the lift as slipped whatever it read after the squeeze
          (without it a thing that read 0.03-0.06 and then fell out is reported as held and gets no retry);
  ramp    an opening rises by at most RAMP of the range per control step (the rate the fingers follow anyway);
  soft    the lift of skills.pick and the legs of skills.transport start gently and run slower (`soft`: the first SOFT_RAMP steps rise
          to SOFT_SLOW of the script's speed), so that the hand brakes less at the start of every control step, where the squeeze dips;
  com     skills.pick ranks its grasp candidates by gravity's lever arm about the closing line too (`choose`: the closing line over
          the centre of mass guessed from the perceived shape, `com_estimate`; a pinch is a hinge about its closing axis);
  probe   skills.pick lifts the thing 2 cm first and looks at it with the head camera (`probe`): if it has turned about the closing
          axis its heavy end is still on the table; the hand sets it down and the next grasp is taken toward that end.
  low     a thing lower than the pads' height: the grasp planner charges a leaned hand more (`plan_kw`), so an upright grasp is taken
          when there is one (a hand leaned about its closing axis holds a low thing by the lower corner of each pad);
  opp     skills.pick charges closing lines whose two contacts do not face each other (`faces`, `face_choose`: the perceived outline
          at an end of the line more than 15 deg off square to the closing axis: a chord of a round body, a tapered body);
  plate   the same for plates thinner than 6.5 mm, stricter, with a charge on ends that meet the pad on a point;
  creep   after the squeeze skills.pick tests whether the reading is still falling (`creep`: the pads are sliding over the thing);
          if it goes on falling the hand opens and the next grasp is taken without spending the lift.
  (The last four can also be named per call: skills.pick(..., hold=("opp", "creep")).)
With RDSK_HOLD unset `command()` returns the script's own commands and `tcp_offset()` the calibrated offset, untouched.

Why (the position controller between the policy and the fingers, from the robot's published control configuration; what was measured
in development is in tasks_dev/skills/HOLD_notes.md):
- every control step the finger target is led from the fingers' present opening to the command over the first RISE of SUBSTEPS
  physics substeps, and at every substep it is kept within LEAD of the present opening. The squeeze of a position-controlled finger is
  stiffness x (how far its target lies inside the thing), so it falls to 1 / (RISE + 1) of its top value at the start of every
  control step and cannot exceed STIFFNESS x LEAD. Fully closed is the tightest command there is (`squeeze`): it gives the highest
  dip and reaches the top soonest; a command near the reading gives the same top but a dip 2-3 times lower.
- both fingers get one target, computed from the one finger whose joint is read back. When the other finger meets the thing first it
  shoves the thing into the read finger, and the hand usually ends with its fingers 10 mm out of step: the read finger at the force
  limit, the other with next to no squeeze and driven open at the start of every step (the reading is then ~0.09 above the thing's
  width). Such one-sided holds dropped about three times as often as even ones (17 of 64 against 15 of 166 held-out carries of a
  35 mm block). When the read finger meets the thing first the hold comes out even far more often (one-sided 6 of 27 grasps against
  24 of 31 when the other finger is first). Not every task has such holds (none in 62 carries of everyday objects).
A real gripper keeps its force once closed and closes its fingers together; sending the closed command steadily and letting the
sensed finger arrive first are the nearest things this interface allows.

Only the command history, the gripper reading and the robot's own geometry are used: nothing from the simulator.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch

from . import calib

# the finger position controller (robot / controller configuration; a real robot's gripper has its own force curve instead)
STIFFNESS = 2300.0  # N per m of target-to-finger distance, per finger
RANGE = calib.GRIPPER_SCALE[1] - calib.GRIPPER_SCALE[0]  # finger joint travel for command 0..1 (m)
LEAD = 0.2 * RANGE  # the target is never more than this ahead of the finger (m)
SUBSTEPS, RISE = 10, 8  # physics substeps per control step; the target reaches the command after RISE of them

OPEN_EPS = 0.004  # a command this much above the reading asks for a wider hand: an opening
STOP_GAP = 0.004  # reading - command above this with still fingers: something is between them
STILL = 0.002  # reading change per step below this: the fingers have stopped
EMPTY = 0.003  # reading within this of the command sent: the fingers closed all the way, the hand is empty
RISE_EPS = 0.015  # part `even`: the reading rising by more than this in one step while the hand is told to close
EVEN_UP = float(os.environ.get("RDSK_HOLD_EVEN_UP", "0.2"))  # ... the command sent is the reading + this. 0.2 (= LEAD / RANGE) leaves
#                  the read finger where it is and brings the other finger back out to it, so the read finger is the one in contact
#                  when the closing goes on. 0.107 (both finger targets where the fingers would hold the thing evenly: the read
#                  finger of a one-sided hold is 5 mm further out than even) evened the fingers too, but most of those holds went
#                  one-sided again at the lift (held-out swap_blocks, same 10 layouts: 9 of 29 holds one-sided against 2 of 29)
EVEN_STEPS = 3  # control steps the even opening is held
CLOSING_AGO = 4  # the script's command must have fallen within this many steps (the hand is being closed, not carrying)
EMPTY_NOW = 0.006  # part `check`: a closed hand reading below this holds nothing (an empty hand reads 0.000-0.003, a 3 mm wall 0.012+)
RAMP = 0.25  # largest rise of an opening command per control step (part `ramp`)
LEAD_Y = float(os.environ.get("RDSK_HOLD_LEAD", "0.0025"))  # part `lead`: the TCP's offset along the closing axis (link6 y) toward the read finger (m)


def parts(value=None):
    """The parts switched on: a frozenset of names from RDSK_HOLD (or from `value`)."""
    v = os.environ.get("RDSK_HOLD", "") if value is None else value
    out = {p.strip().lower() for p in v.split(",") if p.strip()}
    if "firm" in out:
        out = (out - {"firm"}) | {"closed", "lead"}
    return frozenset(out)


PARTS = parts()
_COMMAND_PARTS = frozenset(("closed", "even", "ramp"))


def tcp_offset(offset):
    """The tool centre point in the last link's frame that the kinematics plans with: the calibrated `offset` itself, or with part
    `lead` that point moved LEAD_Y along the closing axis toward the finger whose joint is read back (the +y side of the hand)."""
    if "lead" not in PARTS:
        return offset
    return (offset[0], offset[1] + LEAD_Y, offset[2])


def squeeze(width, cmd=0.0):
    """Finger drive force (N per finger) on a thing `width` m thick held evenly with gripper command `cmd`, at each physics substep of
    a control step (a list of SUBSTEPS values, the first is the dip, the last the top). Zero when the command does not reach inside it.
    Measured on a 35 mm block with command 0: 7-8 N at the first substep, 24.8 N from the fourth on."""
    joint = 0.054 * calib.reading_for(width) + 0.001  # finger joint with the pads on the thing (the reading's zero is fingers touching)
    inside = joint - (calib.GRIPPER_SCALE[0] + RANGE * min(1.0, max(0.0, cmd)))  # how far the commanded finger position lies inside the thing
    if inside <= 0:
        return [0.0] * SUBSTEPS
    return [STIFFNESS * min(LEAD, inside * min(1.0, (i + 1) / (RISE + 1))) for i in range(SUBSTEPS)]


def dip(width, cmd=0.0):
    """The smallest squeeze of a control step (N per finger) on a thing `width` m thick: what has to carry it at the start of every step."""
    return squeeze(width, cmd)[0]


def mean_squeeze(width, cmd=0.0):
    f = squeeze(width, cmd)
    return sum(f) / len(f)


def lost(reading, ref=None):
    """Part `check`: True when a hand that closed on something (reading `ref` after the squeeze) now reads empty: the fingers have
    closed all the way, so nothing is between them. False always when the part is off."""
    return "check" in PARTS and float(reading) < EMPTY_NOW


def one_sided(reading, width, tol=0.004):
    """True when the reading of a closed hand says its fingers are further apart than a thing of `width` m held evenly would keep
    them (by more than tol m of gap): the hold is one-sided (the fingers out of step) or across the thing's edges; either way weak."""
    return calib.gap_of_reading(float(reading)) > float(width) + tol


def watch(ctx, arm, rise=0.025, fall=0.025):
    """A check for `ctx.run(..., until=holding.watch(ctx, arm))` while a hand carries something with the fingers commanded closed: the
    reading then follows the read finger, so a change means the thing moves in the hand. -> a function returning None, or
      'lost'       the reading is empty: nothing is between the fingers;
      'one-sided'  the reading has risen by `rise` since the call: the read finger has been pushed out (the fingers are going out
                   of step, or the thing is turning and wedging them apart); such holds dropped 6 of 17 against 3 of 43 even ones;
      'shifting'   it has fallen by `fall`: the pads are moving onto a thinner part or off an edge.
    Measured on held-out carries (HOLD_notes.md): a rise of 0.025 came 2 or more steps before 4 of 5 drops of a 35 mm block and on 5
    of 26 carries that did not drop (all of those had gone one-sided and turned 9-33 degrees in the hand).
    The script decides what to do (set the thing down and take it again; a hand in the air cannot even its fingers out)."""
    ref = float(ctx.grip[arm])

    def check():
        r = float(ctx.grip[arm])
        if r < EMPTY_NOW and ref > 2 * EMPTY_NOW:
            return "lost"
        if r - ref > rise:
            return "one-sided"
        if ref - r > fall:
            return "shifting"
        return None

    return check


class _Arm:
    __slots__ = ("holding", "still", "empty", "last", "sent", "cmd", "fell", "fix", "fix_cmd", "fixed")

    def __init__(self):
        self.holding, self.still, self.empty, self.last, self.sent = False, 0, 0, None, 1.0
        self.cmd, self.fell, self.fix, self.fix_cmd, self.fixed = 1.0, -10 ** 6, 0, 0.0, False


class Firm:
    """Per-agent state of the firm hold for the two hands. step(arm, reading, cmd, t, moving) -> the command to send.
    reading: the gripper reading at this control step; cmd: the script's command; t: the control step; moving: the arm's joint
    target changed this step."""

    def __init__(self, on=None):
        self.on = PARTS if on is None else frozenset(on)
        self.arm = (_Arm(), _Arm())
        self.changed = [0, 0]  # steps on which the command sent differed from the script's (per arm)
        self.evened = [0, 0]  # times the even opening was sent (per arm)

    def step(self, a, reading, cmd, t=0, moving=False):
        st, out = self.arm[a], float(cmd)
        r = float(reading)
        opening = out > r + OPEN_EPS
        if "closed" in self.on:
            if st.holding:
                st.empty = st.empty + 1 if r - st.sent < EMPTY else 0
                if opening or st.empty >= 2:
                    st.holding, st.still = False, 0
                else:
                    out = 0.0
            else:
                stopped = st.last is not None and abs(r - st.last) < STILL
                st.still = st.still + 1 if (stopped and not opening and r - out > STOP_GAP) else 0
                if st.still >= 2:
                    st.holding, st.empty, out = True, 0, 0.0
        if "even" in self.on:
            if float(cmd) < st.cmd - 0.01:
                st.fell = t
            if opening and not st.fix:
                st.fixed = False  # the hand is being opened: the next closing may be evened again
            if st.fix:
                if moving or opening:
                    st.fix = 0  # the arm has started to move (or the script opens): never loosen a hand that carries
                else:
                    out, st.fix = st.fix_cmd, st.fix - 1
            elif (not st.fixed and not moving and not opening and st.last is not None and t - st.fell <= CLOSING_AGO
                  and st.sent < st.last - OPEN_EPS and r > st.last + RISE_EPS and r > st.sent + STOP_GAP):
                st.fixed, st.fix, st.fix_cmd = True, EVEN_STEPS - 1, min(1.0, r + EVEN_UP)
                out = st.fix_cmd
                self.evened[a] += 1
                st.holding, st.still = False, 0
        if "ramp" in self.on and out > st.sent + RAMP:
            out = st.sent + RAMP
        if abs(out - float(cmd)) > 1e-9:
            self.changed[a] += 1
        st.last, st.sent, st.cmd = r, out, float(cmd)
        return out


def command(ag):
    """The gripper commands (2,) to send for agent `ag` this control step: its script's own (ag.tg, the same object) when no part
    that acts on commands is on; otherwise the firm hold's. Called once per control step by the shell, after the script has acted."""
    if not PARTS & _COMMAND_PARTS:
        return ag.tg
    st = getattr(ag, "_firm", None)
    if st is None:
        st = ag._firm = Firm()
        st.t, st.out, st.tq = None, None, None
    if st.t == ag.t:  # asked again within the same control step (a development recorder): the same answer, the state moves once
        return st.out
    moving = [st.tq is not None and float((ag.tq[a] - st.tq[a]).abs().max()) > 1e-4 for a in (0, 1)]
    before = list(st.evened)
    out = torch.tensor([st.step(a, float(ag.grip[a]), float(ag.tg[a]), ag.t, moving[a]) for a in (0, 1)], dtype=torch.float32)
    st.t, st.out, st.tq = ag.t, out, ag.tq.clone()
    for a in (0, 1):
        if st.evened[a] > before[a]:
            ag.note("hold: evening the fingers", a, round(float(ag.grip[a]), 3), "->", round(float(out[a]), 3))
    if st.changed[0] + st.changed[1] and not getattr(ag, "_firm_noted", False):
        ag._firm_noted = True
        ag.note("hold: firm command in force", sorted(PARTS))
    return out
# ------------------------------------------------------------------------------------------------ round 2 (2026-11-11): soft, com, probe
# Things that turn about the closing axis or come out of the fingers in the lift (tasks_dev/skills/HOLD_notes.md, "Round 2").
# A two-finger pinch is a hinge about its closing axis. A thing whose centre of mass is not under the closing line stays on the table
# with its heavy end while the hand rises, turns in the pads (6-7 deg per control step at the usual lift speed) and leaves them after
# 25-30 deg; a thing pinched well above its centre of mass only swings by atan(lever / depth) and stays.

SOFT_SLOW = float(os.environ.get("RDSK_HOLD_SOFT_SLOW", "0.5"))  # part `soft`: speed of the lift and of the carry legs, as a share of the script's
SOFT_RAMP = int(os.environ.get("RDSK_HOLD_SOFT_RAMP", "4"))  # ... and the first steps of each leg rise to that speed linearly over this many steps
COM_W = float(os.environ.get("RDSK_HOLD_COM_W", "20.0"))  # part `com`: cost per metre of gravity's lever arm about the closing line
COM_FREE = 0.003  # a lever arm up to this is not charged (the centre-of-mass guess is no better than that)
COM_DEPTH = 0.015  # a pinch this far or less above the centre of mass is charged in full; higher ones in proportion less (they swing less)
COM_ERODE = int(os.environ.get("RDSK_HOLD_COM_ERODE", "0"))  # com_estimate: voxel layers peeled off the hull's sides and top before the centroid
HEAD_DENSITY = float(os.environ.get("RDSK_HOLD_HEAD_DENSITY", "1.0"))  # things named in HEAVY_HEAD: density of their thick end against the rest
HEAVY_HEAD = ("hammer", "mallet", "axe", "hatchet", "sledge", "pickaxe", "golf club", "meat tenderizer")  # common sense: the head is the heavy end
PROBE_UP = float(os.environ.get("RDSK_HOLD_PROBE_UP", "0.02"))  # part `probe`: the test lift (m)
PROBE_V = 0.004  # ... its speed (m per control step)
PROBE_TILT = math.radians(float(os.environ.get("RDSK_HOLD_PROBE_TILT", "8")))  # a turn about the closing axis larger than this: set down, grasp again
PROBE_SHIFT = float(os.environ.get("RDSK_HOLD_PROBE_SHIFT", "0.02"))  # the next closing line is sought this far toward the end that sagged (m)
PROBE_W = 30.0  # cost per metre a candidate's closing line misses that point by
PROBE_LOOK = os.environ.get("RDSK_HOLD_PROBE_LOOK", "refit")  # how the tilt is seen: 'refit' (handover.refit: the silhouette's turn) or 'change'
#   ('change': a head image before and after the test lift; the end of the thing that stays on the table does not change in the image)
PROBE_SIDE = 0.012  # 'change': the thing's two sides start this far from the closing line (m; the pads are 22 mm wide)
PROBE_MOVED = 0.12  # 'change': share of a side's pixels that must have changed for that side to count as lifted
PROBE_RATIO = 0.4  # 'change': tilted when one side changed less than this times the other


def soft(m, q0=None, slow=None, ramp=None, force=False):
    """Part `soft` (or force=True, for a script that asks for it whatever the switch): the motion `m` of a hand that holds something,
    re-timed so that it starts gently and runs slower: the first `ramp` control steps rise linearly to `slow` times the motion's own
    speed. The arm, like the fingers, is led from where it is to its target inside every control step and brakes at the start of the
    next one, harder the faster it goes (measured 20 m/s2 at 0.25 m/s, 11 at 0.11), exactly while the squeeze is at its dip.
    m: a Line or a Path (their list of joint targets is resampled along itself; q0 = the joints the motion starts from) or a JointMove
    (its speed and acceleration are scaled). With the part off `m` is returned untouched."""
    if not force and "soft" not in PARTS:
        return m
    slow = SOFT_SLOW if slow is None else float(slow)
    ramp = SOFT_RAMP if ramp is None else int(ramp)
    traj = getattr(m, "traj", None)
    if traj is None:
        if hasattr(m, "v") and hasattr(m, "acc"):
            m.v = m.v * slow
            m.acc = min(m.acc, m.v / max(1, ramp))
        return m
    if q0 is None or getattr(m, "i", 0) or len(traj) < 2:
        return m
    pts = [torch.as_tensor(q0, dtype=torch.float32)] + [torch.as_tensor(q, dtype=torch.float32) for q in traj]
    n, out, s, k = len(traj), [], 0.0, 0
    while s < n - 1e-9:
        k += 1
        s = min(float(n), s + slow * min(1.0, k / (ramp + 1.0)))
        i = min(n - 1, int(s))
        out.append(pts[i] + (pts[i + 1] - pts[i]) * (s - i))
    m.traj = out
    return m


def eroded(P, res, layers=1):
    """Which of the hull's voxel centres P (N, 3; `res` apart) are left when `layers` layers are peeled off its sides and its top (not
    its underside: the table bounds the hull there exactly). A hull carved from a few views is too fat by about a voxel all round,
    which adds relatively more volume to a thin handle than to a thick head and pulls the centroid toward the thin end. -> bool (N,)"""
    P = np.asarray(P, dtype=np.float64)
    I = np.rint((P - P.min(0)) / float(res)).astype(np.int64) + layers + 1
    occ = np.zeros(tuple(I.max(0) + layers + 2), bool)
    occ[I[:, 0], I[:, 1], I[:, 2]] = True
    for _ in range(int(layers)):
        keep = occ.copy()
        keep[1:] &= occ[:-1]
        keep[:-1] &= occ[1:]
        keep[:, 1:] &= occ[:, :-1]
        keep[:, :-1] &= occ[:, 1:]
        keep[:, :, :-1] &= occ[:, :, 1:]
        occ = keep
    return occ[I[:, 0], I[:, 1], I[:, 2]]


def com_estimate(est, prompts=None, head_density=None, erode=None):
    """The centre of mass (3,), env frame, guessed from the perceived shape: the centroid of its volume (uniform density), with
    `erode` voxel layers peeled off the hull first (`eroded`; default RDSK_HOLD_COM_ERODE = 0: none). For things
    whose name says that one end is the heavy one (HEAVY_HEAD; prompts = the thing's names) the thicker third along the long axis
    counts `head_density` times (default RDSK_HOLD_HEAD_DENSITY = 1: off; a steel head on a wooden handle is about 10)."""
    P = np.asarray(est.points, dtype=np.float64)
    n_er = COM_ERODE if erode is None else int(erode)
    while n_er > 0 and len(P) >= 50:
        keep = eroded(P, est.res, n_er)
        if keep.sum() >= max(30, 0.1 * len(P)):
            P = P[keep]
            break
        n_er -= 1
    c = P.mean(0)
    dens = HEAD_DENSITY if head_density is None else float(head_density)
    if dens != 1.0 and prompts and len(P) >= 50 and any(w in str(p).lower() for p in prompts for w in HEAVY_HEAD):
        u = np.array([math.cos(est.yaw), math.sin(est.yaw)])
        s = (P[:, :2] - c[:2]) @ u
        lo, hi = float(s.min()), float(s.max())
        third = (hi - lo) / 3.0
        a, b = s < lo + third, s > hi - third
        w = np.where(a if a.sum() > b.sum() else b, dens, 1.0)
        c = (P * w[:, None]).sum(0) / w.sum()
    return c


def lever(g, com):
    """Gravity's lever arm (m) about the hinge of grasp `g` for a centre of mass at `com`: its horizontal distance from the closing line."""
    d = np.asarray(com, dtype=np.float64)[:2] - np.asarray(g.pos, dtype=np.float64)[:2]
    if getattr(g, "side", False):  # ang is the approach's heading: the closing axis is level and square to it
        n = np.array([math.cos(g.ang), math.sin(g.ang)])
    else:  # ang is the closing axis's heading
        n = np.array([-math.sin(g.ang), math.cos(g.ang)])
    return abs(float(d @ n))


def swing_deg(g, com):
    """How far (deg) a thing pinched by `g` swings about the closing axis before its centre of mass hangs under the pinch."""
    return math.degrees(math.atan2(lever(g, com), max(1e-4, float(g.pos[2]) - float(np.asarray(com)[2]))))


def choose(cands, est, prompts=None, com=None, weight=None, force=False, hold=None):
    """Part `com` (or force=True): grasp candidates re-ranked so that the closing line passes over the centre of mass (com_estimate,
    or `com`): each candidate is charged `weight` per metre of lever arm beyond COM_FREE, less when the pinch is far above the centre
    of mass (then the thing only swings a little). -> the candidates, cheapest first (the same Grasp objects, their cost raised once;
    g.info['lever'] in metres). With the part off the list is returned untouched."""
    cands = face_choose(cands, est, hold)  # round 3, parts `opp` / `plate`: the same list unless one of them is in force
    if not force and "com" not in on(hold):
        return cands
    c = com_estimate(est, prompts) if com is None else np.asarray(com, dtype=np.float64)
    w = COM_W if weight is None else float(weight)
    for g in cands:
        if "lever" in g.info:
            continue
        L = lever(g, c)
        depth = float(g.pos[2]) - float(c[2]) if len(c) > 2 else 0.0
        g.info["lever"] = round(L, 4)
        g.cost += w * max(0.0, L - COM_FREE) * COM_DEPTH / max(COM_DEPTH, depth)
    return sorted(cands, key=lambda g: g.cost)


def probing():
    return "probe" in PARTS


def side_change(ctx, rgb0, q0, P, d, up):
    """For part `probe` with the 'change' look: how much of each side of a held thing changed in the head image between `rgb0` (taken
    with the joints `q0`, before the test lift) and now (after it). P: the thing's perceived points as grasped, d: their signed distance
    from the closing line across it. A side that is carried up changes along its outline; the end that stays on the table does not.
    -> [(share of the side's pixels that changed, the side's pixels) or None when the side is too small to judge] for d > 0 and d < 0."""
    import cv2

    from . import handover as HO
    from .cameras import robot_mask

    cam = ctx.head
    rgb1 = ctx.rgb("cam_head").copy()
    free = ~robot_mask(cam, ctx.arms, q0, grow=1.0) & ~robot_mask(cam, ctx.arms, ctx.q, grow=1.0)
    ch = HO.changed_pixels(rgb1, rgb0) & free
    Hh, Ww = rgb1.shape[:2]
    if len(P) > 6000:
        k = np.random.default_rng(0).choice(len(P), 6000, replace=False)
        P, d = P[k], d[k]
    out = []
    for sgn in (1.0, -1.0):
        sel = sgn * d > PROBE_SIDE
        if int(sel.sum()) < 20:
            out.append(None)
            continue
        r = np.zeros((Hh, Ww), np.uint8)
        for Q in (P[sel], P[sel] + np.array([0.0, 0.0, up])):
            uu, vv, dd = cam.project(Q)
            ok = (dd > 0.02) & (uu >= 0) & (uu < Ww) & (vv >= 0) & (vv < Hh)
            r[vv[ok].astype(int), uu[ok].astype(int)] = 1
        r = cv2.morphologyEx(r, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)).astype(bool) & free
        n = int(r.sum())
        out.append(None if n < 120 else (float((ch & r).sum()) / n, n))
    return out


def probe(ctx, a, plan, est, cands, prompts=None, close=0.0, up=None, tilt=None, shift=None):
    """Part `probe` (skills.pick calls it after the squeeze; a script may call it itself): lift the thing `up` m slowly, look at it
    with the head camera (handover.refit: the turn about the closing axis that fits its silhouette best) and decide:
      - it has not turned by more than `tilt`: -> (None, where the hand is now): the lift goes on from there;
      - it has: its heavy end is still on the table. The hand goes back down, and the candidates in `cands` are charged by how far
        their closing line passes from a point `shift` m toward the end that sagged -> ('tilted', the grasp position): the caller
        opens the hand and takes the next grasp (skills.pick does, as after a slip).
    Uses commands, joints and the head image only."""
    from . import handover as HO, skills as S
    from .motion import Line

    up = PROBE_UP if up is None else float(up)
    tilt = PROBE_TILT if tilt is None else float(tilt)
    shift = PROBE_SHIFT if shift is None else float(shift)
    arms = ctx.arms
    p0 = np.asarray(plan.pos, dtype=np.float64)
    p1 = p0 + np.array([0.0, 0.0, up])
    rgb0, q_before = (ctx.rgb("cam_head").copy(), ctx.q.clone()) if PROBE_LOOK == "change" else (None, None)
    m = Line(arms, a, ctx.q[a], p0, p1, plan.R, close, v=PROBE_V, lim=0.03, cap=20, what="probe_up")
    if not m.ok:
        return None, plan.pos
    yield from ctx.run({a: m}, "probe_up")
    yield from ctx.steps(2)
    r = float(ctx.grip[a])
    if r < EMPTY_NOW:  # nothing between the fingers any more: the lift's own check reports the slip
        return None, p1
    Rn = np.asarray(plan.R.cpu().numpy() if hasattr(plan.R, "cpu") else plan.R, dtype=np.float64)
    u = Rn[:, 1] / float(np.linalg.norm(Rn[:, 1]))
    P = np.asarray(est.points, dtype=np.float64)
    w = np.cross(np.array([0.0, 0.0, 1.0]), u)
    w = w / max(1e-9, float(np.linalg.norm(w)))
    d = (P - p0) @ w
    if PROBE_LOOK == "change":
        sides = side_change(ctx, rgb0, q_before, P, d, up)
        fa, fb = sides
        seen = {"side_change": [None if s is None else [round(s[0], 2), s[1]] for s in sides]}
        if fa is None or fb is None or max(fa[0], fb[0]) < PROBE_MOVED or min(fa[0], fb[0]) > PROBE_RATIO * max(fa[0], fb[0]):
            ctx.note("hold: probe", {**seen, "ok": True})
            return None, p1
        low = w if fa[0] < fb[0] else -w  # the side that did not move is the one still on the table
        fit, ang = {}, 0.0
    else:
        h2 = yield from HO.refit(ctx, S.Held(a, plan, est, r, 0), list(prompts) if prompts else ["object"], about=u, span_deg=40.0)
        fit = h2.info_fit or {}
        ang = float(fit.get("yaw", 0.0))
        seen = {}
        if not fit.get("moved") or abs(ang) < tilt:
            ctx.note("hold: probe", {"turn_deg": round(math.degrees(ang), 1), "iou": None if fit.get("iou") is None else round(float(fit["iou"]), 2), "ok": True})
            return None, p1
        # which end went down: the shape as grasped, turned by the fitted angle about the closing line
        dz = HO._rot_about(P, p0, u, ang)[:, 2] - P[:, 2]
        low = -w if float((dz * d).sum()) > 0 else w
    target = p0[:2] + shift * low[:2]
    for g in cands:
        g.cost += PROBE_W * lever(g, target)
    ctx.note("hold: probe", {"turn_deg": round(math.degrees(ang), 1), "iou": None if fit.get("iou") is None else round(float(fit["iou"]), 2), "ok": False,
                             "low_side": np.round(low[:2], 2).tolist(), "next_over": np.round(target, 4).tolist(), **seen})
    back = Line(arms, a, ctx.q[a], p1, p0, plan.R, close, v=PROBE_V, lim=0.03, cap=20, what="probe_down")
    if back.ok:
        yield from ctx.run({a: back}, "probe_down")
    return "tilted", plan.pos
# ------------------------------------------------------------------------------------------------ round 3 (2026-11-11): low, opp, plate, creep
# Things SQUEEZED OUT by the closing pads (tasks_dev/skills/HOLD_notes.md, "Round 3"): the largest kind of loss in the lift on everyday
# objects. It is contact geometry, so these parts act on the grasp CHOICE (and one on a test before the lift), not on force or speed:
#   low    a thing lower than the pads' height is not pinched with a leaned hand when an upright grasp exists: a hand leaned about its
#          closing axis touches a low thing with the lower corner of each pad only (grasp.plan_pick gets a higher cost per degree of lean);
#   opp    a closing line whose two contacts do not face each other is charged: the perceived outline at each end of the line, inside the
#          pad's width, more than OPP_FREE off square to the closing axis (a chord off a round body's diameter, a tapered body);
#   plate  the same for plates thinner than PLATE_H, stricter (PLATE_FREE) and with a charge on ends that meet the pad on a point
#          (the rule of flat_grips.flat_grasps, on the perceived hull): a thin plate has no height for the pads to hold on a slant;
#   creep  after the squeeze: if the reading fell during it and is still falling (the pads are sliding over the thing), skills.pick
#          holds CREEP_MORE steps more and, if it goes on falling, opens and takes the next grasp without spending the lift
#          (reported as 'slipped', with the note "hold: creeping").
# A script that wants a part whatever the switch passes it by name: skills.pick(..., hold=("opp", "creep")).

LOW_H = float(os.environ.get("RDSK_HOLD_LOW_H", "0.022"))  # part `low`: things whose top is lower than this (the pads' height above the fingertip)
LOW_TILT_W = float(os.environ.get("RDSK_HOLD_LOW_W", "0.004"))  # ... cost per degree of hand lean added to plan_pick's own (0.003)
PAD_HALF_W = 0.010  # half width of the pad across the closing axis used for the contact faces (m; 5.5 mm at the tip, 11 mm 1 cm up)
PAD_HEIGHT = 0.022  # the pads' contact zone above the fingertip (m)
OPP_FREE = float(os.environ.get("RDSK_HOLD_OPP_FREE", "15"))  # part `opp`: degrees off square that cost nothing
OPP_W = float(os.environ.get("RDSK_HOLD_OPP_W", "0.006"))  # ... cost per degree beyond (the search's own scale: 0.012 per mm off the centroid)
OPP_CAP = 0.25  # the largest charge
OPP_ELEV = float(os.environ.get("RDSK_HOLD_OPP_ELEV", "0"))  # 1: the faces' slope in elevation (narrowing upward from the pad's lower edge) counts too
PLATE_H = float(os.environ.get("RDSK_HOLD_PLATE_H", "0.0065"))  # part `plate`: things lower than this
PLATE_FREE = float(os.environ.get("RDSK_HOLD_PLATE_FREE", "5"))  # degrees
PLATE_W = float(os.environ.get("RDSK_HOLD_PLATE_W", "0.010"))  # cost per degree beyond
PLATE_POINT = float(os.environ.get("RDSK_HOLD_PLATE_POINT", "0.08"))  # cost of an end that meets the pad on a point (in proportion to the pad width not met)
CREEP_FALL = float(os.environ.get("RDSK_HOLD_CREEP_FALL", "0.006"))  # part `creep`: the reading fell by this much over the squeeze
CREEP_STEP = float(os.environ.get("RDSK_HOLD_CREEP_STEP", "0.0015"))  # ... and by this much in its last step (and per step afterwards)
CREEP_MORE = int(os.environ.get("RDSK_HOLD_CREEP_MORE", "3"))  # control steps the squeeze is held longer to see whether it settles
_FACE_PARTS = frozenset(("opp", "plate"))
_R3_PARTS = frozenset(("low", "opp", "plate", "creep"))


def on(hold=None):
    """The parts in force for one call: those of RDSK_HOLD plus those a script names (`hold`: a name, a comma list or a sequence of
    names, e.g. skills.pick(..., hold=("opp", "creep"))). With RDSK_HOLD unset and hold=None: none."""
    if not hold:
        return PARTS
    return PARTS | parts(hold if isinstance(hold, str) else ",".join(str(h) for h in hold))


def _edge_slope(x, y, near=0.008):
    """Slope dy/dx of the outer edge y(x) over the bins within `near` of its outermost value (bins further in are not what the pad
    meets). -> (slope, share of the bins within 1.5 mm of the outermost) or (None, share) with fewer than 3 such bins."""
    top = float(y.max())
    k = y >= top - near
    share = float((y >= top - 0.0015 - 1e-9).sum())
    if int(k.sum()) < 3 or float(np.ptp(x[k])) < 1e-6:
        return None, share
    xs, ys = x[k] - x[k].mean(), y[k]
    return float((xs * (ys - ys.mean())).sum() / max(1e-12, (xs * xs).sum())), share


def faces(g, est, half=PAD_HALF_W, pad_h=PAD_HEIGHT):
    """How the perceived shape faces the two pads of top grasp `g`: for the material between the pads (inside the pad's width and
    height) the outline's slope at each end of the closing line.
    -> {'plan': (deg, deg), 'elev': (deg, deg), 'met': (share, share), 'bins': n} or None (a side grasp, or too little material):
      plan  degrees by which the outline at the low / high end is off square to the closing axis, seen from above (0 = the pad meets
            a face square on; a chord off a round body's diameter: asin(offset / radius); a wedge: its half angle);
      elev  degrees by which the face leans back above the pad's lower edge when the thing is widest there (narrowing upward: the
            pads press it down and slide up it in the lift); 0 when its widest part is inside the pad's height;
      met   share of the pad's width over which the outline lies within 1.5 mm of its outermost point (a straight edge: ~1, a point: small)."""
    if getattr(g, "side", False):
        return None
    L = est.local()
    res = float(est.res)
    c = np.asarray(g.pos, dtype=np.float64)[:2] - np.asarray(est.centre, dtype=np.float64)
    u = np.array([math.cos(g.ang), math.sin(g.ang)])
    v = np.array([-u[1], u[0]])
    pu, pv, pz = L[:, :2] @ u - float(c @ u), L[:, :2] @ v - float(c @ v), L[:, 2]
    zt = float(g.zt)
    m = (np.abs(pv) < half) & (pz >= zt - 0.5 * res) & (pz <= zt + pad_h) & (np.abs(pu) <= 0.5 * float(g.cw) + 1.5 * res)
    if int(m.sum()) < 12:
        return None
    pu, pv, pz = pu[m], pv[m], pz[m]
    iv = np.floor(pv / res + 0.5).astype(np.int64)
    iz = np.floor((pz - zt) / res + 0.5).astype(np.int64)
    kv, kz = np.unique(iv), np.unique(iz)
    if len(kv) < 3:
        return None
    hv = np.array([pu[iv == k].max() for k in kv])
    lv = np.array([-pu[iv == k].min() for k in kv])
    xv = kv * res
    n_pad = max(1.0, 2.0 * half / res)
    plan, met = [], []
    for y in (lv, hv):
        s, share = _edge_slope(xv, y)
        plan.append(0.0 if s is None else math.degrees(math.atan(abs(s))))
        met.append(min(1.0, share / n_pad))
    elev = [0.0, 0.0]
    if len(kz) >= 4:
        xz = kz * res
        for j, sgn in enumerate((-1.0, 1.0)):
            y = np.array([(sgn * pu[iz == k]).max() for k in kz])
            if int(np.argmax(y)) <= 1:  # widest at the pad's lower edge: the face above it is what the pad would have to hold
                k = xz <= xz.min() + 0.010
                if int(k.sum()) >= 3:
                    xs = xz[k] - xz[k].mean()
                    s = float((xs * (y[k] - y[k].mean())).sum() / max(1e-12, (xs * xs).sum()))
                    elev[j] = math.degrees(math.atan(max(0.0, -s)))
    return {"plan": (round(plan[0], 1), round(plan[1], 1)), "elev": (round(elev[0], 1), round(elev[1], 1)),
            "met": (round(met[0], 2), round(met[1], 2)), "bins": int(len(kv))}


def face_cost(g, est, hp):
    """Parts `opp` / `plate`: the charge on top grasp `g` for contacts that do not face each other (0.0 for other kinds of grasp);
    what was measured is kept in g.info['faces']."""
    if getattr(g, "side", False) or g.kind != "top":
        return 0.0
    f = faces(g, est)
    if f is None:
        return 0.0
    g.info["faces"] = f
    off = max(f["plan"])
    if OPP_ELEV:
        off = max(off, max(f["elev"]))
    if "plate" in hp and float(est.height) < PLATE_H:
        return min(OPP_CAP, PLATE_W * max(0.0, off - PLATE_FREE) + PLATE_POINT * (1.0 - min(f["met"])))
    if "opp" in hp:
        return min(OPP_CAP, OPP_W * max(0.0, off - OPP_FREE))
    return 0.0


def face_choose(cands, est, hold=None):
    """Parts `opp` / `plate` (or named in `hold`): the candidates with face_cost added once to each (g.info['face_cost']), cheapest
    first. With neither part in force the list is returned untouched."""
    hp = on(hold)
    if not hp & _FACE_PARTS:
        return cands
    for g in cands:
        if "face_cost" in g.info:
            continue
        try:
            fc = face_cost(g, est, hp)
        except Exception:  # a shape the rule cannot read: no charge
            fc = 0.0
        g.info["face_cost"] = round(float(fc), 4)
        g.cost += fc
    return sorted(cands, key=lambda g: g.cost)


def plan_kw(est, hold=None):
    """Part `low` (or named in `hold`): extra keyword arguments for grasp.plan_pick. For a thing lower than the pads' height the cost
    per degree of hand lean is raised (LOW_TILT_W more than plan_pick's own), so that an upright grasp a little off the best line, or
    the other arm's upright grasp, is taken before a leaned one. {} with the part off or a taller thing: plan_pick as it was."""
    if "low" not in on(hold) or float(est.height) >= LOW_H:
        return {}
    import inspect

    from . import grasp as G

    return {"tilt_cost": float(inspect.signature(G.plan_pick).parameters["tilt_cost"].default) + LOW_TILT_W}


def note_plan(ctx, plan, est, hold=None):
    """A note of what the round-3 parts saw for the plan skills.pick is about to carry out (nothing with none of them in force)."""
    hp = on(hold) & _R3_PARTS
    if not hp:
        return
    ctx.note("hold: plan", {"parts": sorted(hp), "height": round(float(est.height), 4), "low": bool("low" in hp and float(est.height) < LOW_H),
                            "plate": bool("plate" in hp and float(est.height) < PLATE_H), "tilt_deg": round(math.degrees(plan.tilt), 1),
                            "faces": plan.g.info.get("faces"), "face_cost": plan.g.info.get("face_cost")})


def squeeze_log(ctx, a, hold=None):
    """Part `creep`: an `until=` for the squeeze of skills.pick that keeps the reading after every step (it never stops the squeeze).
    None with the part off."""
    if "creep" not in on(hold):
        return None
    seq = ctx.mem.setdefault("hold_squeeze", {})
    seq[a] = [float(ctx.grip[a])]

    def log():
        seq[a].append(float(ctx.grip[a]))
        return None

    return log


def creep(ctx, a, close=0.0, hold=None):
    """Part `creep` (a generator; skills.pick calls it after the squeeze): True when the pads are sliding over the thing: the reading
    fell by CREEP_FALL over the squeeze, was still falling in its last step, and went on falling at CREEP_STEP per step while the
    squeeze was held CREEP_MORE steps longer. A hold that has settled by then (a soft thing giving way) is not creeping.
    Uses the gripper reading only. False at once with the part off."""
    if "creep" not in on(hold):
        return False
    seq = (ctx.mem.get("hold_squeeze") or {}).get(a) or []
    if len(seq) < 3 or seq[-1] < 2 * EMPTY_NOW:
        return False
    fall, last = seq[0] - seq[-1], seq[-2] - seq[-1]
    if fall < CREEP_FALL or last < CREEP_STEP:
        return False
    from .motion import Hold

    r0 = seq[-1]
    yield from ctx.run({a: Hold(None, close, n=CREEP_MORE, what="squeeze_more")}, "squeeze_more")
    r1 = float(ctx.grip[a])
    still = r0 - r1 >= CREEP_STEP * CREEP_MORE
    ctx.note("hold: creeping" if still else "hold: settled", [round(r, 4) for r in seq], "->", round(r1, 4))
    return still
