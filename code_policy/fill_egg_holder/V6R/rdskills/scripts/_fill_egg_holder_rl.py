"""Per-egg decisions of scripts/fill_egg_holder.py that were set by exploration (fill_egg_rl, 2026-11-13): how far the grasp point is
shifted towards the finger whose joint the gripper reading reports, which holds are carried on, and how the egg is let go over its cup
(the hand's tilt about its closing axis, the height, the offsets). decide() returns the constants below. Development only: with
RDSK_EGG_EXPLORE set every egg gets random values from RANGES instead (the script logs them; the simulator's truth is joined to the log
afterwards, never here), and RDSK_EGG_ACT="a=1,b=2" fixes single values.
"""

from __future__ import annotations

import os

import numpy as np

# lead (m): the grasp point is this far from the egg's measured centre along the hand's closing axis, so that the egg is nearer the
#   finger on the hand's +y side (its joint is what the gripper reading reports) and that finger meets it first
# refix: after a shut whose reading says the egg sits off the middle, the hand opens a little, moves over by what the reading says
#   and shuts again (once), instead of letting go and starting the pick again
# carry_one / carry_narrow: a hold with the egg off the middle (towards +y / -y) is carried on as it is (e1: 6 of 9 such holds were
#   lost within 16 steps of the carry: off)
# tilt (deg), h (m), dt (m), dl (m): the release over the cup: hand tilted about its closing axis (the held egg's long axis leans
#   with it), the egg's lowest point h above the cups' plate (negative: inside the cup), its lower end's tip dt beyond the cup's
#   centre and dl across
# v (m/step), lim (rad/step): the carry; lv (m/step): the lift
# e_app, e_third (m): where the held egg's centre is taken to be in the hand, beyond the TCP along the approach and along the hand's
#   third axis (p_fill 2026-12-01: were fixed medians read off the simulator's egg poses; now decisions of this table, set from the task's
#   own outcome: per-egg exploration "e9", the egg in its cup or not, dose rule of REPORTS 2026-12-01 p_fill; prior 0 = the grasp
#   aims the TCP at the egg's measured centre)
CONST = {"lead": 0.0022, "refix": 1.0, "carry_one": 0.0, "carry_narrow": 0.0, "slow": 0.006, "tilt": 66.0, "h": 0.002, "dt": 0.0, "dl": 0.0, "v": 0.018, "lim": 0.1,
         "lv": 0.018,
         "e_app": 0.0,  # [src:rl] e9 dose (REPORTS 12-01 19:47 p_fill): flat over -8..8 mm -> the prior 0 (the TCP aimed at the egg's measured centre)
         "e_third": 0.0,  # [src:rl] e9 dose: the middle third (-2.7..2.7 mm) beat both others by > 2 SE -> its middle, 0
         # radial_w: weight of a closing line pointing at the basket's wall in the grasp choice (_fill_egg_holder.egg_grasps); p_fill
         # 2026-12-01: in the truth traces of fill_egg_rl's held-out arm a finger pushed the egg sideways in the last mm of the descent in
         # 83 of 259 closes (held 58% vs 92%), mostly on closing lines pointing at the wall (where the bowl's floor rises)
         "radial_w": 0.03,  # [src:rl] e9 dose: no third better by 2 SE -> V5R's value kept
         # roll_k (rad per unit of `radial`): a closing line pointing at the basket's wall is rolled about the hand's third axis so that
         # the finger on the wall's side is the higher one (the bowl's floor rises there and the eggs lie tilted with it); p_fill
         "roll_k": 0.25}  # [src:rl] e10 dose (REPORTS 12-01 20:43 p_fill): the middle third (0.167-0.333) held 96.9% vs 79.7% / 84.9% -> its middle
RANGES = {
    "e2": {"lead": (0.0005, 0.003), "refix": (0.0, 1.0), "tilt": (40.0, 75.0), "h": (-0.006, 0.02), "dt": (-0.008, 0.008), "dl": (-0.004, 0.004), "v": (0.008, 0.026),
           "lim": (0.04, 0.09), "lv": (0.006, 0.014)},
    "e3": {"lead": (0.0012, 0.0032), "refix": (0.0, 1.0), "tilt": (55.0, 76.0), "h": (-0.004, 0.012), "dt": (-0.006, 0.006), "dl": (-0.003, 0.003), "v": (0.008, 0.02),
           "lim": (0.04, 0.07), "lv": (0.006, 0.014)},
    "e4": {"lead": (0.0014, 0.0032), "along": (-0.003, 0.009), "tilt": (58.0, 76.0), "h": (-0.004, 0.01), "dt": (-0.005, 0.005), "v": (0.008, 0.02), "lim": (0.04, 0.07)},
    "e6": {"lead": (0.0018, 0.0028), "along": (-0.003, 0.009), "tilt": (60.0, 72.0), "h": (-0.002, 0.004), "v": (0.014, 0.026), "lim": (0.06, 0.11), "lv": (0.012, 0.02)},
    "e7": {"slow": (-0.002, 0.009), "tilt": (60.0, 72.0), "v": (0.016, 0.026), "lim": (0.07, 0.11), "lv": (0.012, 0.02)},
    # [src:hand-set] p_fill: the held egg's centre in the hand, +-8 mm around the grasp's aim (wide enough for a dose curve to show a
    # slope, small against the egg's own size)
    "e9": {"e_app": (-0.008, 0.008), "e_third": (-0.008, 0.008), "radial_w": (0.0, 0.4)},  # [src:hand-set] radial_w: from V5R's 0.03 to where it outweighs the room term
    "e10": {"roll_k": (0.0, 0.5)},  # [src:hand-set] up to ~29 deg of roll for a closing line pointing straight at the wall
}
# rim (m): the hand's clearance over the box, above the measured plate (_fill_egg_holder.RIM); wall_in (m): the fingers' clearance inside
#   the basket's measured rim (_fill_egg_holder.WALL_IN); one value of each per episode ("r1" draws both)
EP_RANGES = {"r1": {"rim": (0.0, 0.016), "wall_in": (0.005, 0.045)}}
BINARY = ("refix", "carry_one", "carry_narrow")
_RNG = {}


def decide(ctx, n):
    """The decisions for this script's n-th egg attempt (a dict). Constants unless a development variable is set."""
    act = dict(CONST)
    spec = os.environ.get("RDSK_EGG_EXPLORE", "")
    if spec in RANGES:
        rng = _RNG.get(id(ctx))
        if rng is None:
            rng = _RNG[id(ctx)] = np.random.default_rng(int(os.environ.get("RDSK_EGG_SEED", "0")) * 1000 + int(ctx.i))
        for k, (lo, hi) in RANGES[spec].items():
            act[k] = float(rng.uniform(lo, hi))
            if k in BINARY:
                act[k] = float(act[k] >= 0.5 * (lo + hi))
    for kv in os.environ.get("RDSK_EGG_ACT", "").split(","):
        if "=" in kv:
            k, v = kv.split("=", 1)
            act[k.strip()] = float(v)
    return act


def episode_value(ctx, key):
    """A per-episode value of the script ("rim", "wall_in"): its constant in _fill_egg_holder unless a development variable is set
    (RDSK_EGG_EXPLORE=r1: uniform in EP_RANGES["r1"][key], one value per episode and key; RDSK_EGG_ACT="rim=...,wall_in=..." fixes it)."""
    from . import _fill_egg_holder as H

    val = {"rim": H.RIM, "wall_in": H.WALL_IN}[key]
    spec = os.environ.get("RDSK_EGG_EXPLORE", "")
    if spec in EP_RANGES and key in EP_RANGES[spec]:
        lo, hi = EP_RANGES[spec][key]
        off = {"rim": 500, "wall_in": 700}[key]
        val = float(np.random.default_rng(int(os.environ.get("RDSK_EGG_SEED", "0")) * 1000 + off + int(ctx.i)).uniform(lo, hi))
    for kv in os.environ.get("RDSK_EGG_ACT", "").split(","):
        if kv.strip().startswith(key + "="):
            val = float(kv.split("=", 1)[1])
    ctx.note(key, round(val, 4))
    return val


def rim(ctx):
    return episode_value(ctx, "rim")
