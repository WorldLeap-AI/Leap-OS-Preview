"""Keep an exterior pusher at its working height and withdraw on an obstructed measured pose."""
import numpy as np
import torch
from .. import push as PU
from ..motion import Path
from ._push_watch import withdraw


def error(arms,arm,q,p,R,arrival):
    actual,orientation=arms.fk(arm,q)
    delta=np.asarray(actual)-p
    tilt=np.linalg.norm(np.asarray(orientation)[:,0]-R[:,0])
    # [src:calib] Control tip height first; a tilted finger also changes the position of its supporting face.
    height=max(abs(float(delta[2]))-.0018,0.)
    angle=max(tilt-.055,0.)*.025
    lateral=max(np.linalg.norm(delta[:2])-.003,0.) if arrival else 0.
    return max(height,angle,lateral)


def run(ctx,stroke,motion,height):
    arm=stroke.arm
    threshold=.006  # [src:calib] encoder travel beyond normal closed-pose variation
    references=torch.stack(stroke.traj[stroke.n_down-1:stroke.n_down+stroke.n_push])
    reason="encoder opening under closed command"
    face=stroke.info.get("pushing_face")
    approaching=face is not None
    previous_lag=None
    while float(ctx.grip[arm])<=threshold:
        try:
            tick=next(motion)
        except StopIteration as end:
            return False,end.value
        yield tick
        if tick is not None or float(ctx.grip[arm])>threshold:continue
        dist=(references-ctx.tq[arm]).abs().amax(dim=1)
        idx=int(dist.argmin())
        if float(dist[idx])>1.e-5:continue
        desired,rotation=ctx.arms.fk(arm,ctx.tq[arm])
        desired,rotation=np.asarray(desired),np.asarray(rotation)
        if approaching:
            normal=stroke.direction
            remaining=float((stroke.start-desired[:2])@normal)-face
            # [src:measured] Cartesian IK can put the reference a fraction of a raster cell beyond the measured face.
            approaching=remaining>=-.0002
            if approaching:
                actual=np.asarray(ctx.arms.fk(arm,ctx.q[arm])[0])
                lag=float((desired[:2]-actual[:2])@normal)
                # [src:calib] Sustained lag of half a finger width while the tip is still clear signals an obstructed approach.
                if lag>PU.FINGER_W/2 and remaining+lag>PU.FINGER_W/2:
                    if previous_lag is not None and idx==previous_lag+1:
                        ctx.note("precontact tracking lag",arm,lag,remaining+lag)
                        reason="obstruction before exterior contact"
                        break
                    previous_lag=idx
                else:
                    previous_lag=None
        arrival=idx in (0,len(references)-1)
        best=error(ctx.arms,arm,ctx.q[arm],desired,rotation,arrival)
        if best<=0:continue
        initial=best
        held=stalled=0
        while float(ctx.grip[arm])<=threshold:
            ctx.tg.zero_()
            yield
            held+=1
            remaining=error(ctx.arms,arm,ctx.q[arm],desired,rotation,arrival)
            if remaining<=0:break
            if remaining<best-.0002:  # [src:measured] require a resolvable movement towards the held reference
                best=remaining
                stalled=0
            else:stalled+=1
            if stalled>=4:break  # [src:hand-set] repeated encoder observations distinguish a blocking surface from tracking lag
        ctx.note("working pose hold",idx,initial,held,best,stalled)
        if stalled>=4:
            reason="working pose obstructed"
            break
    motion.close()
    ctx.tq=ctx.q.clone()
    ctx.tg.zero_()
    ctx.note(reason,arm,float(ctx.grip[arm]))
    stroke.info["withdrawal_tcp_xy"]=np.asarray(ctx.arms.fk(arm,ctx.q[arm])[0])[:2].copy()
    up=yield from ctx.call(withdraw,ctx.arms,arm,ctx.q[arm].clone(),max(.05,2*height),pool="cpu")
    if up is not None:
        yield from ctx.run({arm:Path(up,0.,settle_tol=.02,cap=4,what="clear closed tip")},"clear closed tip")
    return True,None
