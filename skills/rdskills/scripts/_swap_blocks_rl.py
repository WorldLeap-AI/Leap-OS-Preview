"""The per-carry correction of scripts/swap_blocks.py (helpers of the correction's motions are in _swap_blocks_lib.py).

Every carry (take a block, carry it, put it down) gets one small set of numbers that change how the script's own motions are made:
decided once before the carry from what the script knows by then (`before`), and once more from the gripper reading right after
the fingers have closed (`after_close`). An empty set leaves the script as it was. The inputs are only things the policy has
itself: which arm, how far the carry goes, the block's width as the wrist camera measured it, the gripper reading.
"""

BEFORE = {"lead": 0.00125, "look": 1, "fix": 2, "re_open": 0.007, "src_max": 0.003}  # for every carry
ONE_SIDED = {"v_up": 0.005, "ease_up": 1, "v": 0.008, "ease": 1, "lim": 0.08}  # added when the reading after the close is clearly wider than the block (the hold is one-sided)
EVEN = {"v_up": 0.005, "ease_up": 1, "v": 0.008, "ease": 1, "lim": 0.08}  # added when it is not


def before(info):
    return dict(BEFORE)


def after_close(info):
    return dict(ONE_SIDED if info.get("one_sided") else EVEN)
