"""'Stack the three blocks with different textures.' (stack_blocks, standard and random modes: one script, the same code).

The head camera finds the blocks (SAM 3 with the instruction's noun and a synonym), a coarse shape of each comes from the head image
and monocular depth (no motion), and the set is the n block-like things that a hand can grasp, alike in size and different in look.
_stack_blocks_plan.plan then decides where the stack stands (a block where it is, or one carried first to a free spot in the middle
of the table) and which hand brings which block, from IK reach of the robot model; both hands then work side by side, each block
measured with a low and a top wrist look before it is grasped, only one hand at the stack at a time; a hand whose share is done waits
at the observation pose. The end (skills.work_until_done): the head camera checks that no block of the set is off the stack; if so,
both hands go home, otherwise what is off the stack is carried onto it (and if nothing could be set up, the script looks and plans again).
Nothing comes from the task's configuration or assets: the order does not matter, any block can be the base."""

from .. import skills as S
from ..ground import script
from . import _stack_blocks_plan as P

WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}  # [src:instruction] count words
SYNONYMS = {"block": ["block", "cube"], "cube": ["cube", "block"], "brick": ["brick", "block"]}  # common words for the same things


@script(r"stack the (?P<count>two|three|four|five|six|\d+) (?P<noun>block|cube|brick)s with different (?P<attr>[a-z]+)")
def stack_set(ctx, count, noun, attr):
    n = WORDS.get(count.lower()) or int(count)
    prompts = SYNONYMS.get(noun.lower(), [noun.lower()])
    state = {"st": None, "group": None}

    def attempt(ctx):
        """Look, choose the set, plan and build. -> True when a plan was built."""
        yield from S.observe_pose(ctx)
        group, others = yield from P.look_set(ctx, prompts, n)
        if len(group) < 2:
            ctx.note("not enough blocks seen", len(group))
            ctx.result["fail"] = "seen %d" % len(group)
            return False
        pl = yield from ctx.call(P.plan, ctx.arms, ctx.q.clone(), group, others, ctx.mem.get("obst_pts"), pool="cpu")
        if pl is None:
            ctx.note("no plan: the hands do not reach")
            ctx.result["fail"] = "no plan"
            return False
        ctx.note("plan", pl["kind"], "base", pl["base"], "spot", [round(float(v), 3) for v in pl["xy"]], "jobs", pl["jobs"], "est_steps", pl["steps"], "skipped", pl["skipped"])
        ctx.result.update(plan=pl["kind"], est_steps=pl["steps"])
        st = yield from P.build(ctx, group, pl, prompts)
        state.update(st=st, group=group)
        ctx.result["stacked"] = st.n
        ctx.result["built_at"] = ctx.t
        return True

    def check(ctx):
        st = state["st"]
        if st is None:
            return False, None
        loose, fell, others = yield from P.look_loose(ctx, st, state["group"], prompts, n)
        if ctx.shell.hook:  # development: where everything really is when the check decides
            ctx.shell.hook("all", ctx, {"tag": "check " + ("done" if not loose else "not done")})
        return (not loose), (loose, fell, others)

    def repair(ctx, what):
        if state["st"] is None or what is None:  # nothing built yet: look and plan again
            ok = yield from attempt(ctx)
            return ok
        did = yield from P.fix_loose(ctx, state["st"], prompts, *what)
        ctx.result["repair"] = ctx.result.get("repair", 0) + bool(did)
        ctx.result["stacked"] = state["st"].n
        return did

    yield from attempt(ctx)
    yield from S.work_until_done(ctx, check, repair)
