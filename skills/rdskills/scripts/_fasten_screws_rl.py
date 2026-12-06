"""One correction per screw for scripts/fasten_screws.py (its private helper), decided once before the screw is started and carried out
by the script's own motions (_fasten_screws_act.screw and the carry plan).

Where the numbers come from: trials of this script's own "take the nut, carry it over the screw, let it drop, grip, turn" step in the
simulator, each with one fixed randomly drawn correction (grip height, hand going down per turn / per re-grip / once, drop height,
finger opening, total turn, stroke, speed, sideways offset of the placement) and with the script's measurement errors as they are in
full episodes. The outcome (did the nut end on the screw) was read from the simulator; a critic fitted to it (the chance of ending on
as a function of the correction) ranked the corrections, and the ones it ranked high were then compared with no correction on the same
starts. Nothing is read at run time but which arm works and the steps left.

What was learned: the losses were not the nut slipping in the fingers. With the hand kept at one height, a nut that sits a little
off-centre on the screw's end can turn round and round without its thread catching. A hand that goes down a little as it turns pushes
the thread start in: 98 % of such trials ended on against 90 % without, and 1, 2 and 3 mm per turn did equally well (so the rate need
not match the thread; 2 is used). Pressing once or sinking at every re-grip did nearly as well; more turns, another speed, another
drop height or a sideways offset showed no further gain once the hand goes down (about 200 such trials), so they are left at zero.
"""

from __future__ import annotations

import dataclasses

import numpy as np

LEAD = 0.002  # m the hand goes down per full turn while it turns the nut
PRESS = 0.0  # m the hand goes down once after gripping the dropped nut
SINK = 0.0  # m the hand goes lower at every re-grip
SHIFT = {0: (0.0, 0.0), 1: (0.0, 0.0)}  # per arm: where the nut is put relative to the measured axis (x, y) in m
SPEED = None  # rad per control step while turning (None: the script's own)
EXTRA_TURN = 0.0  # deg added to the total turn when there is time for it
STEPS_PER_SCREW = 520  # what one more screw of this arm needs (take, carry, turn, back up), to keep the extra turn from costing a later screw


def decide(arm, rod, nut, steps_left=None, screws_left=1):
    """-> the correction dict for _fasten_screws_act.screw (keys: lead, press, sink, w, turn, dx, dy, drop; all optional)."""
    act = {}
    if LEAD:
        act["lead"] = LEAD
    if PRESS:
        act["press"] = PRESS
    if SINK:
        act["sink"] = SINK
    if SPEED:
        act["w"] = SPEED
    dx, dy = SHIFT.get(arm, (0.0, 0.0))
    if dx or dy:
        act["dx"], act["dy"] = dx, dy
    if EXTRA_TURN and (steps_left is None or steps_left > STEPS_PER_SCREW * max(1, screws_left) + 150):
        act["turn"] = EXTRA_TURN
    return act


def corrected(rod, act):
    """The rod as the nut is aimed at it: its measured axis moved by the correction's offset (a copy; the measurement is kept)."""
    dx, dy = float(act.get("dx", 0.0)), float(act.get("dy", 0.0))
    if not dx and not dy:
        return rod
    return dataclasses.replace(rod, xy=np.asarray(rod.xy, dtype=np.float64) + np.array([dx, dy]))
