"""Firm hold: what is sent to the fingers while a hand holds something, which finger meets a thing first, and what squeeze a hold gets.

Off by default. The environment variable RDSK_HOLD switches parts on (a comma list; `firm` = `closed,lead`):
  closed  once a hand holds something (its fingers are stopped short of the command by a thing between them), every gripper command
          that is not an opening is replaced by fully closed (0.0) until the script opens the hand or the hand is found empty;
  lead    the tool centre point used for all planning lies LEAD_Y (2.5 mm, RDSK_HOLD_LEAD in metres) off the midpoint of the fingers,
          toward the finger whose joint the gripper reading reports, so that this finger meets a thing first when the hand closes;
  even    when the reading goes UP while the hand is being closed and the arm stands still (the read finger has been pushed back:
          the hold is turning one-sided), the fingers are sent for EVEN_STEPS steps to the opening at which both would touch the
          thing evenly (the reading + EVEN_UP), then the script's closing goes on: the fingers start the squeeze together;
  check   skills.pick counts a hand whose reading has fallen to empty during the lift as slipped whatever it read after the squeeze
          (without it a thing that read 0.03-0.06 and then fell out is reported as held and gets no retry);
  ramp    an opening rises by at most RAMP of the range per control step (the rate the fingers follow anyway).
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
  width). Such one-sided holds are the ones that turn and drop. When the read finger meets the thing first the hold comes out even.
A real gripper keeps its force once closed and closes its fingers together; sending the closed command steadily and letting the
sensed finger arrive first are the nearest things this interface allows.

Only the command history, the gripper reading and the robot's own geometry are used: nothing from the simulator.
"""

from __future__ import annotations

import os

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
EVEN_UP = float(os.environ.get("RDSK_HOLD_EVEN_UP", "0.107"))  # ... the command sent is the reading + this. 0.107 puts both finger
#                  targets where the fingers would hold the thing evenly (a one-sided hold has the read finger 5 mm further out than
#                  even, and a command exceeds the reading it produces on a held thing by LEAD / RANGE = 0.2: 0.2 - 0.005 / RANGE);
#                  0.2 leaves the read finger where it is and only brings the other finger back out to it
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
