"""'Stack the three bowls together.': nest open containers (bowls, cups, ...) into one stack (scripts/_stack_bowls_stack.py), then
keep checking with the head camera that every bowl meant stands on the stack; when it does, both hands go home ('together' = one
stack; skills.work_until_done: the check, the reset after a 'done' and the repair of what is off the stack). The noun in the
instruction is the SAM 3 prompt; the count word says how many."""

from .. import skills as S
from ..ground import script
from ._stack_bowls_stack import Stacker

WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}  # [src:instruction] count words


@script(r"stack the (?:(?P<count>\w+) )?(?P<noun>bowl|cup|pot|basket|plate|dish)(?:e?s)? (?:together|up|into)")
def stack_nested(ctx, count, noun):
    # fast: the quicker timing (a rim-pinched bowl sags in the fingers for as long as it is held);
    # bind: the count in the instruction is binding: only the best matches of the first look are stacked, clutter is left alone
    sk = Stacker(ctx, [noun], WORDS.get((count or "").lower(), 3), nest=True, fast=True, bind=True)  # [src:instruction] 3 when no count word
    yield from sk.first(ctx)
    ctx.result["stacked"] = None if sk.stack is None else sk.stack["n"]
    if ctx.shell.hook:  # development: where everything really is when the first round is over
        ctx.shell.hook("all", ctx, {"tag": "stacked"})
    yield from S.work_until_done(ctx, sk.check, sk.repair)
