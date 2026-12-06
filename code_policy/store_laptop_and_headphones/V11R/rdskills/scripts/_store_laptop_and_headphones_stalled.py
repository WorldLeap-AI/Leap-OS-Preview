"""拍下同一次扶持中的屏幕。在第二次侧滑后，只有实拍屏面和可达圆弧都成立才试推。"""
import numpy as np
from .. import calib, seg, skills
from ..cameras import robot_mask
from . import _store_laptop_and_headphones_act as act
from . import _store_laptop_and_headphones_laptop as pickup
from . import _store_laptop_and_headphones_reseat as reseat
from . import _store_laptop_and_headphones_stalled_reference as reference
from . import _store_laptop_and_headphones_stalled_face as face
from . import _store_laptop_and_headphones_stalled_route as route


class Observations:
    def __init__(self, ctx, world):
        self.ctx = ctx
        self.world = world
        self.pairs = []
        self.last_image = None

    def braced(self):
        return (not self.world.get('anchor_release') and not self.world.get('anchor_gone')
                and self.world.get('anchored') is not False and float(self.ctx.grip[0]) > pickup.EMPTY)

    def capture(self):
        ctx = self.ctx
        if not self.braced():
            return False
        image = ctx.vision
        if image is None:
            return False
        if image is not self.last_image:
            head = (ctx.head,ctx.rgb('cam_head').copy(),robot_mask(ctx.head,ctx.arms,ctx.q))
            wrist = (ctx.wrist_cam(0),ctx.rgb(calib.WRIST_NAMES[0]).copy(),skills.wrist_self_mask(ctx,0))
            self.pairs.append((head,wrist))
            self.last_image = image
        return True

    def monitor(self, guard):
        self.capture()
        samples = 0
        def until():
            nonlocal samples
            why = guard()
            samples += 1
            # [src:hand-set] Sample moving images every five controller observations and at each segment boundary.
            if samples % 5 == 0 or why:
                self.capture()
            return why
        return until


def estimate(world, opening, original, pairs):
    observed = world.get('est',{}).get('lap')
    if observed is None:
        return
    profile = reference.push_profile(observed.views,original)
    if profile is None:
        return
    return face.reconstruct(opening,world['roles']['lap']['mask'],profile[2],pairs)


def current_names(views,lid):
    words = ('laptop screen','laptop keyboard')
    masks = []
    for _,image,_ in views:
        # [src:hand-set] Use the ordinary SAM threshold and exclude tiny components.
        found = seg.segmenter().many(image,words,.15,100)
        masks.append([list(zip(*found[word])) for word in words])
    return face.named(views,lid,masks)


def retry(ctx,history,original,obstacles,limit):
    world = history.world
    opening = (ctx.head,world['head_rgb'],world['excl'])
    def current():
        if not history.capture() or len(history.pairs)<2:
            return
        views = history.pairs[-1]
        exposure = history.last_image
        measured = yield from ctx.call(estimate,world,opening,original,list(history.pairs),pool='cpu')
        if measured is None:
            return
        lid, details = measured
        passed, coverage = yield from ctx.call(current_names,views,lid)
        if not passed or exposure is not ctx.vision:
            return
        ctx.note('lid: remeasured stopped screen',dict(details,coverage=[round(x,2) for x in coverage]))
        return lid

    before = yield from current()
    if before is None:
        return False
    exposure = history.last_image
    # The recorder holds the episode's images. Use only the current arm readings for the next move.
    result = yield from ctx.call(route.plan,ctx.arms,ctx.q[1].clone(),ctx.q[0].clone(),
                                 calib.gap_of_reading(ctx.grip[0])/2,before,obstacles,pool='cpu')
    if result is None or exposure is not ctx.vision:
        return False
    entry, trial, rest, expected = result
    axis = np.r_[before['ex'],0.]
    lag = act.lag_guard(ctx,1,limit,warm_up=False)
    def guard():
        if not history.braced():
            return 'brace released'
        return lag() or ('side deflection' if reseat.outward(ctx,1,axis)>calib.FINGER_THICK else None)
    ctx.note('lid: short push on observed screen',dict(entry=len(entry),trial=len(trial),remaining=len(rest)))
    for label,path in (('lid_observed_contact',entry),('lid_observed_trial',trial)):
        why = yield from ctx.run({1:act.path_motion(path,0.,label)},label,until=history.monitor(guard))
        if why:
            return False
    after = yield from current()
    if after is None or not route.progressed(before,after,expected):
        ctx.note('lid: short push had no confirmed screen travel')
        return False
    ctx.note('lid: free edge followed short push')
    why = yield from ctx.run({1:act.path_motion(rest,0.,'lid_observed_arc')},'lid_observed_arc',until=guard)
    return not why

