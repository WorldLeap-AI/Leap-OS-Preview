"""'Stack the three bowls together.': nest open containers (bowls, cups, ...) into one stack (rdskills.stacking.build_stack), then both
hands go home. The noun in the instruction is the SAM 3 prompt; the count word says how many."""

from .. import skills as S
from ..ground import script
from ..stacking import build_stack

WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


@script(r"stack the (?:(?P<count>\w+) )?(?P<noun>bowl|cup|pot|basket|plate|dish)(?:e?s)? (?:together|up|into)")
def stack_nested(ctx, count, noun):
    # fast: the quicker timing (a clean episode took 480 of the 800 steps; a second round after one failed placement did not fit);
    # bind: the count in the instruction is binding: only the best matches of the first look are stacked, clutter is left alone
    stack = yield from build_stack(ctx, [noun], WORDS.get((count or "").lower(), 3), nest=True, budget=800, fast=True, bind=True)
    ctx.result["stacked"] = None if stack is None else stack["n"]
    if ctx.shell.hook:  # development: where everything really is when the script thinks it is done
        ctx.shell.hook("all", ctx, {"tag": "stacked"})
    yield from S.go_home(ctx)
    yield from S.hold(ctx)
