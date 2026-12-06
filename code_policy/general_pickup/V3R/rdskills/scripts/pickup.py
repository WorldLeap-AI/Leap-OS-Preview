"""'Pick up the <object> by N cm.': find the object the phrase names, measure it with a wrist look, grasp it from its perceived shape,
lift. Everything comes from the instruction and the images."""

import os

from .. import grasp as G, skills as S
from . import _pickup_rl as P
from ..ground import phrase_prompts, script

OPEN_VESSELS = ("bowl", "cup", "mug", "pot", "pan", "saucepan", "basket", "bucket", "dish", "plate", "tray", "vase", "jar", "pitcher", "kettle")

# a low look bounds the height, a top look gives the outline from above (without it the hull of a 4 cm tall object is ~3 cm too deep
# along the viewing direction, and grasps across it are rejected or miss: held-out s101, 4 of 7 failures)
LOOKS = tuple(os.environ.get("RDSK_PICK_LOOKS", "low,top").split(","))
# after an object slipped out of the hand (it fell somewhere), look where it is now before the next try (the grasp module's own rule
# decides whether a plain miss is looked at too: _pickup_rl.DEFAULT['relook_missed'])
RELOOK = bool(int(os.environ.get("RDSK_PICK_RELOOK", "1")))


@script(r"pick up the (?P<desc>.+?) by (?P<cm>\d+(?:\.\d+)?) ?cm")
def pick_up(ctx, desc, cm):
    prompts = phrase_prompts(desc)
    lift = float(cm) / 100.0 + 0.05  # a margin over what is asked: the object can sag in the fingers
    yield from S.observe_pose(ctx)
    found = yield from S.see(ctx, prompts, consensus=True, threshold=0.08)
    yield from S.scene(ctx)
    if not found:  # nothing for the phrase: the thing in the scene that the phrase's noun fits best, else give up
        found = yield from S.see(ctx, prompts[-1:] + ["object"], threshold=0.05)
    if not found:
        ctx.note("target not found")
        ctx.result["fail"] = "not found"
        yield from S.hold(ctx)
    target = found[0]
    est = yield from S.inspect(ctx, target, prompts, looks=LOOKS)
    if est is None or not est.ok:
        ctx.result["fail"] = "no estimate"
        yield from S.hold(ctx)
    obst, other = S.obstacles_except(ctx, target.mask)
    cands = yield from ctx.call(G.candidates, est, pool="cpu")
    if prompts[-1].lower().rstrip("s") in OPEN_VESSELS and est.size[1] > 0.075:
        # common sense about the category: an open vessel too wide to span is taken by its wall (one finger inside), like a person does
        rim = G.rim_grasps(est)
        for g in rim:
            g.cost += 0.05
        cands = sorted(cands + rim, key=lambda g: g.cost)
    held = yield from P.pick(ctx, est, lift=lift, retries=1, cands=cands, other_mask=other, relook=prompts if RELOOK else None, relook_on=("slipped",))
    ctx.result["held"] = held is not None
    if held is None:
        ctx.result["fail"] = "grasp"
    yield from S.hold(ctx)
