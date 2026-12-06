"""A narrow slot in the top of a thing, and lowering a held thin thing edge first into it: the names collected in one place.

Nothing is defined here: the functions live, unchanged, in disc_vision.py (seeing the slot), disc_plan.py (hand poses) and
disc_steps.py (the steps), merged from the coin-into-bank port. Import from here when a task only needs the slot part:

  seeing     surface_region, slot_candidates     pixels of a surface that are much darker than it and long and thin
             slot_view_job(cam, rgb, prompts, self_mask, z, ...)   one wrist image -> the slot's pixels and line in that view
             fit_slot(views, z0)                 plane sweep over several views -> dict: the slot's middle (x, y, z), heading, half length
             slot_relative(cam, uv, z, T_tcp)    (across, turn): how far the slot lies off the plane the held thing hangs in. The wrist
                                                 camera is in that plane, so this is the misalignment itself; a depth error only scales it
             tip_vs_slot(...)                    the same from the held thing's own lowest pixels against the slot's line
  poses      plan_insert(arms, arm, q_near, c_hand, r, slot, depth)   hand straight down over the slot, the held disc's plane along it
             slot_look(arms, arm, q_near, slot_xy, z_top, sigma)      a wrist look along the slot from above
  steps      look_at_slot(ctx, arm, st), slot_view(ctx, arm, st, kind, tag)   two looks from two heights; st["slot"] is the fit
             insert(ctx, arm, held, st) = insert_edge   carry over the slot, two slot-guided corrections on the way down, the edge 8 mm
                                                 into the slot, let go, rise. held: dict(arm, c_hand, r); st: the steps' shared dict
Held-out in simulation (coin into a slot with +-1.75 mm of room): the slot located to <= 0.4 mm across, <= 0.6 mm along, <= 1.2 mm in
height; the disc's centre within 0.0-0.8 mm of the slot's line at release. For round pegs into round holes see insertion.py.
"""

from .disc_plan import insert_rot, plan_insert, slot_look  # noqa: F401
from .disc_steps import insert, look_at_slot, slot_view  # noqa: F401
from .disc_vision import fit_slot, slot_candidates, slot_on_plane, slot_relative, slot_view_job, surface_region, tip_vs_slot  # noqa: F401

insert_edge = insert
