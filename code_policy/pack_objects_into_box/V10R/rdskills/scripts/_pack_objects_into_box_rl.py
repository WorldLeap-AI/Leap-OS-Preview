"""Per-item decisions for scripts/pack_objects_into_box.py that were learned in simulation (pack_rl, 2026-11-12).

Each pick-and-place of one thing gets one small vector of offsets ("knobs") on the script's own decisions; the script's own planning
and motion code carries them out. All zeros = the script as it was written by hand. The inputs are the script's own measurements (what
it saw with the cameras, the joints, the step count): nothing from the simulator.

knob (unit 1.0)   what it changes
  v_carry         speed of the carry from the lift to the release pose: x exp(0.4)
  v_exit          speed of the way out of the box and back to the observation pose: x exp(0.5) (joint moves x exp(0.3))
  v_app           speed of the approach to the grasp: x exp(0.4) (joint moves x exp(0.3))
  transit         height at which the thing is carried over the near wall: + 1.5 cm
  front           stand-off of the pose in front of the box from its near wall: + 2 cm
  entry           how far inside the near wall the thing comes in before it goes down: + 1.2 cm
  slot_t          where across the box it is put: + 2 cm (away from the robot)
  rel_z           height at which it is let go: + 1.5 cm
  clear           margin around the box for turning the thing over: + 2 cm
  gu              where along the thing the fingers close: its centre shifted towards its front by gu x its length (a thing pinched
                  away from its centre of mass turns in the fingers, hangs lower and meets the near wall)
  side (0 / 1)    1: one more way for a thing lying out beyond an end of the box: turned over just outside the box's end on the
                  line in front of it, then along the near wall to the front
  wallx (0 / 1)   1: a grasp whose hand or arm would touch the box (the planner's own model) is not used at all (as written it
                  only costs more); the thing is then relayed via the middle of the table by the arm on its own side
  ehi (0 / 1)     1: the last step in front of the near wall and the way over it are raised as far as the arm reaches (up to 4 cm)
  slide (0 / 1)   1: the planner may also carry the thing, as grasped, along a line in front of the box that keeps the turning circle
                  clear of the box, turn it there and then go straight to the box (before it falls back on turning on the way)

Once per episode, modes(): defer (0 / 1) 1: a thing one arm cannot both take and put in is left for after the others (the relay via
the middle of the table takes as long as a whole pick-and-place).

In development the evaluation tool's hook may hand in the knobs (exploration: random offsets, recorded with the outcome); the official
route has no hook and uses act() below.
"""

import math

KNOBS = ("v_carry", "v_exit", "v_app", "transit", "front", "entry", "slot_t", "rel_z", "clear", "slide", "gu", "side", "wallx", "ehi")
MODES = ("defer", "track", "nodrag", "track2", "nearlast")
LIMIT = 2.0
ZERO = {k: 0.0 for k in KNOBS}


def gain(kn, name, c):
    """Speed factor exp(c * knob): exactly 1.0 for a zero knob."""
    return math.exp(c * float((kn or ZERO).get(name, 0.0)))


def act(obs):
    """The deployed per-item knobs. What the exploration in simulation supported (factorial runs, each switch on for half of the
    pick-and-places, 575 direct ones; the outcome = the task's own conditions for that thing right after it):
      slide = 1: with the learned front decision on, 58 % of direct pick-and-places counted against 42 % with both off (the slide way
        by itself halves the times the box is knocked away, but only helps once the fronts are right);
      v_exit = 0.8 (the way out 1.5 times faster): +7 +- 5 points, 8 steps less, the box knocked 11 mm less.
    Left at zero because they did not help: a faster carry (-6 +- 4 points), carrying higher over the wall (-8 +- 5), a larger
    stand-off in front of the box (-3 +- 6), and the nine-dimensional random offsets of the first two runs (no effect to see).
    Round 2 (2026-11-13/14), ehi = 1: the last step in front of the near wall and the way over it go up as far as the arm reaches there
      (up to 4 cm; the reach, the joint jump and the clearance from the walls are the script's own model checks). In the factorial run e7
      (seed 118-119, 135 episodes, ehi on for half of the pick-and-places, 387 direct ones): the box knocked > 15 mm while coming in 17 %
      -> 11 %, the thing ended outside the box 17 % -> 12 %, counted 74 % -> 78 %. The 4 cm cap was set by hand, not tuned; on a real
      arm check first that the raised pose is still reached (the script falls back to the old height when it is not)."""
    return dict(ZERO, slide=1.0, v_exit=0.8, ehi=1.0)


# Will one arm be able to both take a thing and put it in (no relay via the middle of the table)? A logistic fit on what the head camera
# gives before anything is measured: the thing's and the box's place on the table (pack_rl exploration, 187 things; 5-fold AUC 0.84).
# Features: x, y, box x, box y, s, t (box frame), |s|, |x - box x|, x * box x, on the other half of the table, |box x|, max(t, 0).
RANK_MU = (0.0432, -0.146, 0.0592, -0.0295, -0.0225, -0.1104, 0.2724, 0.284, -0.0027, 0.5294, 0.1528, 0.0165)
RANK_SD = (0.2553, 0.0771, 0.1694, 0.0368, 0.3131, 0.1242, 0.156, 0.1549, 0.0414, 0.4991, 0.0941, 0.0418)
RANK_W = (1.8548, 0.1163, -0.5434, 0.3461, 0.1891, 0.2882, 0.1725, -0.6247, -0.5783, 0.4393, 0.4752, -0.8209, -0.8001)


def p_direct(o):
    x, y = o["xy"]
    s, t = o["st"]
    bx, by = o["box_xy"]
    f = (x, y, bx, by, s, t, abs(s), abs(x - bx), x * bx, float((x > 0) != (bx > 0)), abs(bx), max(0.0, t))
    z = RANK_W[0] + sum(w * (v - m) / d for w, v, m, d in zip(RANK_W[1:], f, RANK_MU, RANK_SD))
    return 1.0 / (1.0 + math.exp(-z))


def rank_learned(things):
    """The things one arm can probably take and put in first (among themselves in the script's own order), the ones that probably
    need a relay last: a relay takes as long as a whole pick-and-place and an episode has time for four or five."""
    p = [p_direct(o) for o in things]
    return sorted(range(len(things)), key=lambda i: (p[i] < 0.5, i))


def rank(things):
    """The deployed order of the things outside the box (list of dicts: kind, xy, size, box-frame position; in the script's own order)
    -> a permutation of range(len(things)) or None for the script's own order. The learned ranking below (rank_learned) scored lower
    than the script's own order in exploration (22 +- 3 against 32 +- 4 points per episode): not used, None."""
    return None


# Which end of a thing is its front: an odd logistic score on the script's own measurements (fronts.front_of's info), > 0 = the +u end
# of the long axis. Learned from 259 placements whose outcome the simulator told (pack_rl exploration, 2026-11-12); leave-one-episode-out
# 92 % right for vehicles (the script's part votes: 73 %) and 93 % for long tools (82 %).
#   vehicles: hood = sum of score * tanh(u / 1.5 cm) of the "car hood" masks; dh = (h0 - h1) / 5 mm; dw = (w1 - w0) / 3 mm (both
#     clipped to +-2): the narrower end is the front;
#   long tools: dw where the wider end is >= 3.5 cm wide (a head on a handle: the wide end is the front) and where it is not (a brush
#     on a grip: the narrow end is the front) - whatever word named the thing.
FRONT_W_VEHICLE = {"hood": 1.215, "dh": 1.687, "dw": -2.487}
FRONT_W_TOOL = {"dw_big": 1.076, "dw_small": -1.5}
FRONT_ON = True  # the deployed switch (development: the hook may set it per thing). On fresh layouts, things placed with it on:
# vehicles 16/17 right (the script's votes would have been right for 10 of them), long tools 27/30 (24).


def _finite(v):
    return v is not None and v == v and abs(v) < 1e9


def front_features(finfo):
    h, w = finfo.get("h") or [None, None], finfo.get("w") or [None, None]
    dh = max(-2.0, min(2.0, (h[0] - h[1]) / 0.005)) if _finite(h[0]) and _finite(h[1]) else 0.0
    dw = max(-2.0, min(2.0, (w[1] - w[0]) / 0.003)) if _finite(w[0]) and _finite(w[1]) else 0.0
    wmax = max([v for v in w if _finite(v)] or [0.0])
    hood = sum(float(sc) * math.tanh(float(u) / 0.015) for name, sc, u in (finfo.get("parts") or []) if name == "car hood")
    return {"hood": hood, "dh": dh, "dw": dw, "dw_big": dw if wmax >= 0.035 else 0.0, "dw_small": dw if wmax < 0.035 else 0.0}


def front_learned(rule, finfo):
    """-> (+1: the +u end is the front | -1: the other end | 0: no opinion, keep the script's), score."""
    W = FRONT_W_VEHICLE if rule == "vehicle" else FRONT_W_TOOL if rule in ("narrow", "wide") else None
    if W is None or not finfo or finfo.get("h") is None:
        return 0, 0.0
    f = front_features(finfo)
    z = sum(wt * f[k] for k, wt in W.items())
    if abs(z) < 0.3:
        return 0, z
    return (1 if z > 0 else -1), z


def front_switch(ctx):
    on, src = None, "actor"
    hook = getattr(ctx.shell, "hook", None)
    if hook:
        on = hook("pack_rl_front", ctx, {})
        src = "hook" if on is not None else src
    if on is None:
        on = 1.0 if FRONT_ON else 0.0
    ctx.note("pack_rl_front", float(on), src)
    return float(on) > 0.5


# round 2 (2026-11-13): track = before each thing and each round, find the box again with the head camera and measure it again where
# it stands if it is not where the script thinks; nodrag = no opening slide of the box.
# track2 = the tracker takes head-only shifts up to 6 cm / 12 deg and distrusts a new measure that is > 8 cm from the head view.
# nearlast = a thing whose only way to the box is 'turn on the way' is taken after the other things.
# Deployed (candidate c2): nodrag and nearlast on, the rest off. Round 2 exploration, episode-level effects (least
# squares over episodes, e7: 135 episodes, each switch on in half): nodrag +4.0 +- 5.5, nearlast +2.5 +- 5.6, track -6.0 +- 5.7 (each
# box measure costs ~40 steps and a knocked box is often already turned or out of reach: off). nodrag also did better in the
# earlier round-2 runs (90 episodes). Their constants were set by hand.
MODES_ON = {"defer": 0.0, "track": 0.0, "nodrag": 1.0, "track2": 0.0, "nearlast": 1.0}


def modes_default():
    """The deployed episode switches. Leaving relays for last scored lower in exploration (18 +- 3 against 23 +- 3): off.
    No opening slide of the box (nodrag) and 'turn on the way' things last (nearlast): on (see MODES_ON)."""
    return dict(MODES_ON)


def modes(ctx):
    if "pack_rl_modes" in ctx.mem:
        return ctx.mem["pack_rl_modes"]
    m, src = None, "actor"
    hook = getattr(ctx.shell, "hook", None)
    if hook:
        m = hook("pack_rl_modes", ctx, {})
        src = "hook" if m is not None else src
    if m is None:
        m = modes_default()
    m = {k: float(m.get(k, MODES_ON[k])) for k in MODES}
    ctx.mem["pack_rl_modes"] = m
    ctx.note("pack_rl_modes", m, src)
    return m


def switch(ctx, name):
    return modes(ctx)[name] > 0.5


def decide(ctx, obs):
    a, src = None, "actor"
    hook = getattr(ctx.shell, "hook", None)
    if hook:
        a = hook("pack_rl", ctx, {"obs": obs})
        src = "hook" if a is not None else src
    if a is None:
        a = act(obs)
    kn = {k: float(min(LIMIT, max(-LIMIT, float(a.get(k, 0.0))))) for k in KNOBS}
    ctx.note("pack_rl", {k: round(v, 3) for k, v in kn.items()}, obs, src)
    return kn


def order(ctx, things):
    perm, src = None, "actor"
    hook = getattr(ctx.shell, "hook", None)
    if hook:
        perm = hook("pack_rl_order", ctx, {"things": things})
        src = "hook" if perm is not None else src
    if perm is None:
        perm = rank(things)
    elif perm == "learned":  # development: the learned ranking, switched on by the hook for a share of the episodes
        perm, src = rank_learned(things), "hook_learned"
    if perm is None or sorted(perm) != list(range(len(things))):
        perm, src = list(range(len(things))), "script"
    ctx.note("pack_rl_order", list(perm), things, src)
    return list(perm)
