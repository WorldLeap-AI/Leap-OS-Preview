"""Hand-to-hand handover of SMALL things in the air: the names collected in one place.

Nothing is defined here. Three handovers exist in the library, for three kinds of thing:

  handover.handover(ctx, held)                 one script moves both arms in turn. The receiver's grasp is searched on the perceived
                                               shape of the thing in the giver's hand (any shape with a free part >= 7 cm from the giver's
                                               fingers); with prompts the head camera first measures how the thing has turned in the fingers
  handover.handover_hanging(ctx, held, ...)    long tools: the giver lets the tool hang straight down, the receiver takes the handle level
  this module, two more, each validated on its own task:
    fingertip to fingertip (a thin disc: a coin)          plan_tip_to_tip(arms, giver, c_hand, q_g, q_t) -> dict or None
                                                          give_tip(ctx, arm, held, st), take_tip(ctx, arm, st)
        both hands level, pointing at each other; the giver holds the disc by one edge, the taker closes on the other edge 5 mm from the
        giver's fingertips. The two sides are separate generators for ctx.parallel; they meet through named signals in ctx.mem
        (flag / has / wait_flag) and the shared dict st (st["hand"] = the plan). From disc_plan.py / disc_steps.py.
    a round body (a bottle, a can) on its way to an opening   plan_handover(arms, g, r, held, q_g, q_r, bodies_top, opening) -> dict
                                                          give(ctx, W, g, held, plan), receive(ctx, W, r)
                                                          hold_fit_job, refit_held, receiver_grasps
        the giver holds the body over the middle so that the receiver can take its free part and then reach the opening; the two sides
        meet through the shared dict W; refit_held measures how the body hangs in the giver's fingers (yaw, pitch and a slide along
        the approach axis) and moves the receiver's grasp the same way. From roundbody_moves.py (shapes: roundbody.InHand).
What they have in common (and what any new one should keep): the receiver comes in along its own approach with the giver already still;
it closes and squeezes a few steps before the giver opens; the giver opens FULLY, waits, and backs out along its own fingers (a hand that
opens half way and leaves at once takes the thing with it).
Held-out in simulation: the coin lost in about 1 handover of 10; the round bodies handed over in 10 of the 16 times the pose was reached.
"""

from .disc_plan import HAND_GAP, HAND_SPOTS, PRE_HAND  # noqa: F401
from .disc_plan import plan_handover as plan_tip_to_tip  # noqa: F401
from .disc_steps import flag, has, wait_flag  # noqa: F401
from .disc_steps import give as give_tip  # noqa: F401
from .disc_steps import take as take_tip  # noqa: F401
from .roundbody_moves import give, hold_fit_job, plan_handover, receive, receiver_grasps, refit_held  # noqa: F401
