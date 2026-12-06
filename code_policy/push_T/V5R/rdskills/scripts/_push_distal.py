"""Place the visible end pad against an exterior edge and keep the finger roots above the workpiece."""
from functools import lru_cache
import math
import numpy as np
import torch
from .. import calib
from ..motion import Path
from . import _push_distal_sweep
from ._push_watch import withdraw


@lru_cache(maxsize=1)
def model():
    return calib.distal_finger_calibration()


@lru_cache(maxsize=1)
def sweep_model():
    return calib.distal_sweep_calibration()


def working_depth(height):
    # [src:calib] Leave clearance to the table and keep the load within the distal end pad.
    return min(14,math.floor((height-.0025)*1000))


def sites(shape,opt,depth):
    return _push_distal_sweep.choose(shape.points(),opt,sweep_model(),depth,shape.res)


def monitor(ctx,stroke,motion,height):
    arm=stroke.arm;ref=torch.stack(stroke.traj);working=False
    while True:
        try:tick=next(motion)
        except StopIteration as end:return end.value
        yield tick
        if tick is not None:continue
        if not working:working=float((ref-ctx.tq[arm]).abs().amax(1).min())<1.e-5
        if not working:continue
        tcp,R=ctx.arms.fk(arm,ctx.q[arm])
        gap=float(tcp[2])+float((model()["proximal"]@np.asarray(R)[2]).min())-calib.TABLE_Z-height
        if gap>=.002:continue  # [src:calib] Keep the portion behind the complete end pad above the measured top.
        motion.close();ctx.tq=ctx.q.clone();ctx.tg.zero_()
        ctx.note("distal clearance retreat",gap)
        stroke.info["withdrawal_tcp_xy"]=np.asarray(ctx.arms.fk(arm,ctx.q[arm])[0])[:2].copy()
        up=yield from ctx.call(withdraw,ctx.arms,arm,ctx.q[arm].clone(),max(.05,2*height),pool="cpu")
        if up is not None:yield from ctx.run({arm:Path(up,0.,settle_tol=.02,cap=4,what="clear distal tip")},"clear distal tip")
        return True,None
