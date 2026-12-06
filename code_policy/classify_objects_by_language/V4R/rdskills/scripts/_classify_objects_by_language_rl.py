"""The constants of the grasp, the carry and the release (helper module of classify_objects_by_language.py).

PARAMS holds the values the script uses. They were read from restarts of recorded grasps with these values varied (each start
run once per value: the dose-response of one grasp, carry and release) and from whole episodes with groups of them switched on
(simulator truth only scored the outcome). Values that showed no gain stay at what the script did before (grasp point, fingertip
height, closing and lifting speed, planning costs, lowering speed). A development tool may put ctx.mem["corr"] = {name: value}
for the job at hand (exploration around these values); the deployed policy never has that entry.
Inputs of everything here: the gripper reading, the perceived shape, the plan. No meshes, no layout facts."""

from __future__ import annotations

PARAMS = {
    # grasp
    "dy": 0.0,          # m: the grasp point moved along the hand's closing axis
    "ds": 0.0,          # m: ... along the hand's third axis (across the fingers)
    "dz": 0.0,          # m: ... along world z (fingertips higher)
    "close_ramp": 0.2,  # gripper command per step while closing
    "squeeze": 3,       # steps held closed before the lift
    "v_lift": 1.0,      # factor on the lift speed
    "lift_ease": 0,     # 1: cosine-eased lift
    "wide_cw": 0.055,   # m: grasps across more than this are charged wide_cost in the first planning pass
    "wide_cost": 0.03,
    "tilt_cost": 0.003, # planning cost per degree of hand lean
    "tiers": 0,         # 1: grasps across at most wide_cw are planned first (hand lean <= 15 deg, then <= 30), before the passes above
    "free_turn": 0,     # 1: a grasp may also be planned with the thing turned by one of TURNS on the way (more hand headings reach the container)
    "thin_read": 0.008,  # a reading between this and skills.SLIP_READ after the squeeze = something thin is held (below skills.SLIP_READ: no change)
    # carry
    "empty_check": 1,   # 1: a hand that reads empty when the carry starts has lost the thing: report it instead of carrying nothing
    "v_carry": 2.0,     # factor on the carry speed (and on its per-step joint limit)
    "v_wide": 0.75,      # further factor on the carry speed for holds wider than WIDE_READ
    "v_down": 1.0,      # factor on the lowering speed
    # release
    "rel_open": 0.015,    # m: let go by opening only this much wider than the hold (0: open fully); the hand opens fully after it has risen
    "rel_dz": 0.0,      # m: the release height moved (negative: lower into the container)
    "rel_ramp": 0.3,    # gripper command per step while letting go
    "rel_settle": 2,    # steps between letting go and rising
    # after something went wrong
    "miss_refind": 1,   # 1: after a grasp that closed on nothing or lost the thing in the lift, look at the table again from the survey view (not the old place again)
    "refind_keep": 1,   # 1: the thing found again nearest to where it was lost keeps the kind it had; a thing lost twice goes to the end of the list
    "pick_retries": 0,  # further grasps at the same estimate inside one pick
    "avoid_bad": 1,     # 1: a grasp that missed, slipped or lost the thing is not planned again for a thing at that place
    "cont_clear": 1,    # 1: no grasp whose open fingers would come down inside a container's footprint (shrunk by cont_shrink)
    "cont_shrink": 0.015,  # m: the measured footprint is over-sized (the head view alone); fingers may come this far inside it
    "relay_back": 1,    # 1: no grasp plan for the arm that serves the container -> the other arm, if it reaches the thing, sets it down nearer
    # relays
    "relay_gap": 0.12,  # m: a relay spot's distance from every other relay spot in use (from every known thing: 8 cm)
    "relay_defer": 1,   # 1: no free relay spot now -> the job waits and is tried again later (0: it is given up)
    "relay_hold": 1,    # 1: a relay spot is taken from the moment it is chosen (0: only once the thing lies there: both arms can choose the same spot at the same moment)
    "relay_look": 1,    # 1: before a relayed thing is taken from its spot, it is looked for again from the survey view (0: taken where it was set down)
    # two arms
    "steal": 2,         # n > 0: an arm with nothing left takes a waiting job of the other arm that it can do itself (a container both reach), if the other has n or more waiting
    # rounds
    "rounds": 5,        # [src:hand-set] a place things have been taken from in this many surveys' jobs is left alone (V3R: at most 5 surveys)
    # perception
    "cont_margin": -0.02,  # m: a thing whose centre lies inside a container's measured footprint grown by this counts as in it
}
WIDE_READ = 0.33  # a hold this wide (reading) counts as wide for v_wide (about 3.9 cm between the pads)
TURNS = (45.0, -45.0, 90.0)  # deg: turns of the thing between grasp and release that free_turn may plan


def par(ctx, name):
    corr = ctx.mem.get("corr") if isinstance(getattr(ctx, "mem", None), dict) else None
    if corr and name in corr:
        return corr[name]
    return PARAMS[name]
