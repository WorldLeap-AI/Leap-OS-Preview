"""原参考停在终点时，由两指的实际覆盖范围判断是否已经能合爪。"""
import numpy as np
from .. import calib,holding
from . import _pack_objects_into_box_pad_volume as volume
from . import _pack_objects_into_box_settled_section as section


def pad_corners(half):
    # [src:model] fingertip, upper pad edge, inner face and its two lateral edges in the TCP frame.
    return np.array([[x,y,z] for x in (calib.TIP,calib.TIP-calib.PAD_H)
                     for y in (-half,half) for z in (-holding.PAD_HALF_W,holding.PAD_HALF_W)])


def maximum_displacement(corners,first,second):
    return float(np.linalg.norm(first[0]-second[0]+corners@(first[1]-second[1]).T,axis=1).max())


def guard(ctx,a,motion,plan,est,blocked):
    cell=float(est.res)
    corners=pad_corners(min(float(plan.g.half),calib.OPEN_GAP/2))
    target=(np.asarray(plan.pos),np.asarray(plan.R))
    anchor=None
    quiet=0
    evaluated=False
    probed=False
    def check():
        nonlocal anchor,quiet,evaluated,probed
        stop=blocked()
        if stop:
            return stop
        # [src:measured] the requested final joint reference must actually have been sent.
        if float((ctx.tq[a]-motion.goal_q).abs().max())>1e-5:
            anchor=None
            quiet=0
            evaluated=False
            probed=False
            return None
        p,R=ctx.arms.fk(a,ctx.q[a])
        pose=(np.asarray(p),np.asarray(R))
        if anchor is None or maximum_displacement(corners,anchor,pose)>cell/4:  # [src:hand-set] a quarter of a measured voxel
            anchor=(pose[0].copy(),pose[1].copy())
            quiet=0
            evaluated=False
            probed=False
            return None
        quiet+=1
        # [src:hand-set] require the pad envelope to settle over several consecutive independent joint readings.
        if quiet<5:
            return None
        reason=None
        distance=maximum_displacement(corners,target,pose)
        if not evaluated:
            evaluated=True
            if distance<=cell:
                reason='within measured voxel'
            elif distance<=calib.PAD_H/2 and volume.opposing(est,plan.g,pose[0],pose[1]):
                reason='opposing pad overlap'
        # [src:hand-set] Before probing a differently sized cross-section, require twelve stable readbacks with the final reference applied.
        if reason is None and not probed and quiet>=12:
            probed=True
            # [src:model] A stationary hand within one pad height can close if the actual opposed pad patches both contain measured material.
            if distance<=calib.PAD_H and section.capturable(est,plan.g,pose[0],pose[1],ctx.grip[a]):
                reason='settled opposed section'
        if reason is None:
            return None
        ctx.note('grasp pads settled',a,reason,round(1000*distance,2),round(1000*cell,2))
        return 'pads at grasp'
    return check
